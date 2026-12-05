"""工作区分配器：字节记账、按需切分、排队/退回、暂停期间并行分配。"""

import threading

import numpy as np
import pytest

from app import model
from app.workspace import JobState, WorkspaceFullError, WorkspaceManager


def make(total_bytes=240):  # 30 个 float64，单行最大宽 10
    return WorkspaceManager(total_bytes)


# 确定性溢出样例：相邻同号极大值叠加超过 float64 上限
OVERFLOW_ROW = np.array([1.7e308, -1.7e308] * 4)          # n=8，需 192B
OVERFLOW_ROW_PARTIAL = np.array([1.7e308, 1.7e308, -1.7e308])
# 宽 4 的确定性溢出行（含相邻同号极大，2/4 列非有限），用于已拿区单
OVERFLOW_ROW_N4 = np.array([1.7e308, 1.7e308, -1.7e308, 1.0])


def test_byte_accounting_includes_idle_region():
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64))  # 需 3*4*8=96B
    assert job.state == JobState.READY
    # 容得下额外一列 → 借宽区按 W=n+1=5 全宽计算，独占 15 元素
    assert job.compute_width == 5
    assert job.held_bytes == 15 * 8                     # 闲置列也计入
    assert job.required_bytes == 12 * 8
    assert job.idle_bytes == 3 * 8                      # 仅多出的一列为闲置
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 15 * 8
    assert snap["free_bytes"] == 240 - 15 * 8
    assert snap["free_regions_elements"] == [[15, 30]]
    assert job.allocations == 1 and snap["total_allocations"] == 1


def test_exact_fit_when_no_room_for_extra_column():
    mgr = make(240)  # 30 元素
    # 宽 10：需 30 元素恰好等于容量，额外一列需 33 → 放不下，按精确 n 切
    job = mgr.submit(np.arange(10, dtype=np.float64))
    assert job.compute_width == 10
    assert job.held_bytes == 30 * 8
    assert job.idle_bytes == 0
    assert mgr.snapshot()["free_regions_elements"] == []


def test_paused_job_keeps_region_and_other_fitting_job_runs():
    mgr = make(240)
    short = mgr.submit(np.arange(4, dtype=np.float64))  # 占 15 元素，暂停中
    assert short.state == JobState.READY
    # 暂停期间持续独占
    assert mgr.snapshot()["free_regions_elements"] == [[15, 30]]
    # 另一张放得下的单照常分配（剩余 15 元素容得下宽 4 的 12 元素需求）
    other = mgr.submit(np.ones(4, dtype=np.float64))
    assert other.state == JobState.READY
    assert other.region_start == 15
    # 两个暂停单各占 15 元素，工作区打满
    assert mgr.snapshot()["used_bytes"] == 240
    # 两单互不干扰，各自分数正确
    d1 = mgr.resume(short.id)
    d2 = mgr.resume(other.id)
    assert d1.state == d2.state == JobState.DONE
    assert len(d1.scores) == 4 and len(d2.scores) == 4


def test_temporarily_unfull_job_queues_then_dispatched():
    mgr = make(240)
    short = mgr.submit(np.arange(4, dtype=np.float64))   # 暂停，占 15
    other = mgr.submit(np.ones(4, dtype=np.float64))     # 暂停，占 15 → 打满
    long_job = mgr.submit(np.arange(9, dtype=np.float64))  # 需 27，暂时放不下
    assert long_job.state == JobState.QUEUED

    result = {}
    t = threading.Thread(target=lambda: result.update(mgr.resume(long_job.id).to_dict()))
    t.start()
    t.join(timeout=0.5)
    assert t.is_alive()  # 仍在等区

    mgr.resume(short.id)  # 只释放 15 元素：共 15 空闲，仍不够 27，继续排队
    t.join(timeout=1)
    assert t.is_alive() and long_job.state == JobState.QUEUED
    mgr.resume(other.id)  # 再释放 → 合并为整段 30 元素，排队单自动安置
    t.join(timeout=2)
    assert not t.is_alive()
    assert result["state"] == "done" and len(result["scores"]) == 9


def test_oversized_job_rejected_immediately():
    mgr = make(240)  # 最大宽 10
    with pytest.raises(WorkspaceFullError):
        mgr.submit(np.arange(11, dtype=np.float64))
    rejected = mgr.snapshot()["jobs"][0]
    assert rejected["state"] == "rejected"
    # 退回不占区，正常单照样能跑
    ok = mgr.submit(np.arange(3, dtype=np.float64))
    assert ok.state == JobState.READY


def test_release_merges_adjacent_free_regions_and_reuses():
    mgr = make(480)  # 60 元素
    j1 = mgr.submit(np.arange(6, dtype=np.float64))  # 切 [0,21)，W=7
    j2 = mgr.submit(np.arange(4, dtype=np.float64))  # 切 [21,36)，W=5
    assert mgr.snapshot()["free_regions_elements"] == [[36, 60]]
    mgr.resume(j2.id)
    mgr.resume(j1.id)
    # 相邻区段释放后合并回完整一段，宽区可复用
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 60]]
    again = mgr.submit(np.arange(19, dtype=np.float64))  # 需 57，+3=60 → 借到 W=20
    assert again.state == JobState.READY
    assert again.region_start == 0 and again.compute_width == 20
    assert mgr.snapshot()["free_regions_elements"] == []


def test_resume_is_idempotent_for_done_job():
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64))
    done = mgr.resume(job.id)
    again = mgr.resume(job.id)
    assert again.state == JobState.DONE
    assert again.scores == done.scores


# --------------------------------------------------------------------- #
# 出分失败处理：溢出 / 卷积抛错 / 区段归还 / 排队接手 / 终态语义
# --------------------------------------------------------------------- #
def test_unscorable_row_rejected_at_submit_without_taking_space():
    mgr = make(240)
    with pytest.raises(WorkspaceFullError) as ei:
        mgr.submit(OVERFLOW_ROW)
    assert "无法出分" in str(ei.value)
    snap = mgr.snapshot()
    job = snap["jobs"][0]
    assert job["state"] == "rejected"
    assert job["scores"] is None                      # 无分数
    assert job["held_bytes"] == 0 and snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 30]]  # 一字节没占
    assert "非有限值" in job["failure_reason"]
    # 工作区完好，正常单照常提交并出分
    ok = mgr.submit(np.arange(4, dtype=np.float64))
    assert ok.state == JobState.READY
    done = mgr.resume(ok.id)
    assert done.state == JobState.DONE and len(done.scores) == 4


def test_extreme_finite_row_pauses_resumes_and_scores_match_standalone():
    """极端有限但仍可出有限分数的行：暂停/继续照常，逐列与原宽单算一致。"""
    mgr = make(240)
    row = np.full(4, 1.7e308)  # 同号极大、系数抵消，结果有限
    job = mgr.submit(row)
    assert job.state == JobState.READY and job.held_bytes > 0
    done = mgr.resume(job.id)
    assert done.state == JobState.DONE
    np.testing.assert_allclose(
        np.asarray(done.scores), model.score_standalone(row), rtol=1e-12, atol=1e-12
    )
    assert mgr.snapshot()["used_bytes"] == 0


def test_resume_overflow_marks_failed_keeps_reason_no_scores_and_frees_region():
    mgr = make(240)
    # 绕过提交预演，直接造一个已拿区的单，验证 resume 路径自身的兜底
    job = Job_for_overflow(mgr)
    assert job.state == JobState.READY
    failed = mgr.resume(job.id)
    assert failed.state == JobState.FAILED
    assert failed.scores is None
    assert failed.region_start is None and failed.held_bytes == 0
    assert "非有限值" in (failed.failure_reason or "")
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 30]]


def Job_for_overflow(mgr):
    """构造一个已分配但提交预演未拦截的溢出单（验证 resume 路径自身兜底）。"""
    job = mgr.submit(np.arange(4, dtype=np.float64))  # 先正常拿区（宽 4）
    job.row = OVERFLOW_ROW_N4.copy()
    in_buf, _, _ = mgr._buffers_for(job)
    in_buf[: job.width] = job.row
    return job


def test_convolution_exception_fails_job_and_releases_region(monkeypatch):
    mgr = make(240)
    a = mgr.submit(np.arange(4, dtype=np.float64))
    b = mgr.submit(np.ones(4, dtype=np.float64))  # 工作区打满
    q = mgr.submit(np.arange(9, dtype=np.float64))  # 需 27 → QUEUED
    assert q.state == JobState.QUEUED

    def boom(*_a, **_k):
        raise RuntimeError("卷积核执行失败(模拟)")
    monkeypatch.setattr(model, "score_in_workspace", boom)

    result = {}
    t = threading.Thread(target=lambda: result.update(mgr.resume(a.id).to_dict()))
    t.start()
    t.join(timeout=2)
    assert not t.is_alive()
    assert result["state"] == "failed"
    assert result["scores"] is None and "卷积" in result["failure_reason"]
    assert a.state == JobState.FAILED and a.held_bytes == 0
    # 失败单区段已归还；b 释放后整段合并，排队单按原规则接手并出分
    monkeypatch.undo()
    mgr.resume(b.id)
    done_q = mgr.resume(q.id)
    assert done_q.state == JobState.DONE and len(done_q.scores) == 9
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 30]]


def test_failed_job_resume_is_idempotent_and_keeps_reason(monkeypatch):
    mgr = make(240)
    job = Job_for_overflow(mgr)
    first = mgr.resume(job.id)
    assert first.state == JobState.FAILED
    reason = first.failure_reason
    # 再点继续：不重算、不抛错、原因保留
    again = mgr.resume(job.id)
    assert again.state == JobState.FAILED
    assert again.failure_reason == reason and again.scores is None


def test_failed_and_rejected_jobs_are_clearable():
    mgr = make(240)
    with pytest.raises(WorkspaceFullError):
        mgr.submit(OVERFLOW_ROW)          # REJECTED
    failed = mgr.resume(Job_for_overflow(mgr).id)  # FAILED
    assert failed.state == JobState.FAILED
    mgr.clear_history()
    assert mgr.snapshot()["jobs"] == []


def test_failure_does_not_block_status_or_other_jobs():
    mgr = make(240)
    bad = mgr.resume(Job_for_overflow(mgr).id)
    good = mgr.submit(np.arange(3, dtype=np.float64))
    # 状态查询始终可读，失败单与正常单同框
    snap = mgr.snapshot()
    states = {j["id"]: j["state"] for j in snap["jobs"]}
    assert states[bad.id] == "failed" and states[good.id] == "ready"
    done = mgr.resume(good.id)
    assert done.state == JobState.DONE
    # 失败单记录仍在且可查
    assert mgr.get_job(bad.id).state == JobState.FAILED
