"""Flask API 冒烟测试（test client，不起真实端口）。"""

import json

import numpy as np
import pytest

from app import model
from app.model import score_standalone
from app.server import create_app


@pytest.fixture()
def client():
    app = create_app(workspace_bytes=240)  # 30 元素，最大宽 10
    app.testing = True
    return app.test_client()


# 确定性溢出灰度行（输入全有限，两层卷积后全列非有限）
OVERFLOW_ROW = [1.7e308, -1.7e308] * 4


def test_submit_pause_resume_full_flow(client):
    row = [12, 45, 8, 33, 0, 27]
    r = client.post("/api/jobs", json={"row": row})
    assert r.status_code == 201
    job = r.get_json()
    assert job["state"] == "ready"          # 提交即暂停
    assert job["width"] == 6
    assert job["compute_width"] == 7        # 借到宽区 W=n+1
    assert job["idle_bytes"] == 3 * 8
    assert job["scores"] is None

    r2 = client.post(f"/api/jobs/{job['id']}/resume")
    done = r2.get_json()
    assert r2.status_code == 200 and done["state"] == "done"
    np.testing.assert_allclose(done["scores"], score_standalone(np.array(row)))

    snap = client.get("/api/status").get_json()
    assert snap["used_bytes"] == 0 and snap["total_allocations"] == 1


def test_accepts_delimited_string_row(client):
    r = client.post("/api/jobs", json={"row": "1, 2 3 4"})
    assert r.status_code == 201 and r.get_json()["width"] == 4


def test_rejected_when_job_alone_cannot_fit(client):
    r = client.post("/api/jobs", json={"row": list(range(11))})  # 超最大宽 10
    assert r.status_code == 422
    assert "超过工作区上限" in r.get_json()["error"]
    assert client.get("/api/status").get_json()["used_bytes"] == 0


def test_queued_then_served_after_release(client):
    r1 = client.post("/api/jobs", json={"row": list(range(9))})  # 占 27/30
    assert r1.get_json()["state"] == "ready"
    r2 = client.post("/api/jobs", json={"row": list(range(5))})  # 需 15，暂放不下
    assert r2.get_json()["state"] == "queued"

    client.post(f"/api/jobs/{r1.get_json()['id']}/resume")
    r3 = client.post(f"/api/jobs/{r2.get_json()['id']}/resume")
    assert r3.get_json()["state"] == "done"


def test_bad_requests(client):
    assert client.post("/api/jobs", json={}).status_code == 400
    assert client.post("/api/jobs", json={"row": ""}).status_code == 400
    assert client.post("/api/jobs/nope/resume").status_code == 404


def test_clear_history(client):
    r = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    client.post(f"/api/jobs/{r.get_json()['id']}/resume")  # DONE 后才可清理
    client.post("/api/clear")
    assert client.get("/api/status").get_json()["jobs"] == []

    # 活跃（暂停）单不受清理影响
    r2 = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    client.post("/api/clear")
    jobs = client.get("/api/status").get_json()["jobs"]
    assert [j["id"] for j in jobs] == [r2.get_json()["id"]]


# --------------------------------------------------------------------- #
# 出分失败：溢出退回 / 卷积抛错 / 列表可刷新 / 排队单接手
# --------------------------------------------------------------------- #
def test_overflow_row_rejected_at_submit_and_list_still_loads(client):
    r = client.post("/api/jobs", json={"row": OVERFLOW_ROW})
    assert r.status_code == 422
    body = r.get_json()
    assert "无法出分" in body["error"] and "非有限值" in body["error"]

    snap = client.get("/api/status")
    assert snap.status_code == 200
    data = snap.get_json()
    assert data["used_bytes"] == 0
    job = data["jobs"][0]
    assert job["state"] == "rejected" and job["scores"] is None
    assert job["failure_reason"]
    # 严格 JSON：不允许裸 NaN/Infinity token（前端 JSON.parse 不会再崩）
    json.loads(json.dumps(data, allow_nan=False))


def test_resume_overflow_returns_failed_payload_without_nan(client, monkeypatch):
    # 正常提交拿区，再令工作区出分路径报非有限，验证 resume 兜底
    r = client.post("/api/jobs", json={"row": [1.0, 2.0, 3.0, 4.0]})
    jid = r.get_json()["id"]

    def raise_nonfinite(*_a, **_k):
        raise model.ScoringError("出分含非有限值（模拟）")
    monkeypatch.setattr(model, "score_in_workspace", raise_nonfinite)

    rr = client.post(f"/api/jobs/{jid}/resume")
    assert rr.status_code == 200  # 失败是业务终态，不是 5xx
    failed = rr.get_json()
    assert failed["state"] == "failed"
    assert failed["scores"] is None and failed["failure_reason"]
    # 整个状态快照严格可序列化，单据列表能继续自动刷新
    data = client.get("/api/status").get_json()
    json.loads(json.dumps(data, allow_nan=False))
    assert data["used_bytes"] == 0


def test_convolution_error_frees_region_and_queued_job_takes_over(client, monkeypatch):
    r1 = client.post("/api/jobs", json={"row": list(range(4))})   # 占 15
    r2 = client.post("/api/jobs", json={"row": [1.0] * 4})        # 占 15，打满
    rq = client.post("/api/jobs", json={"row": list(range(9))})   # 排队
    assert rq.get_json()["state"] == "queued"

    def boom(*_a, **_k):
        raise RuntimeError("卷积核执行失败(模拟)")
    monkeypatch.setattr(model, "score_in_workspace", boom)
    rf = client.post(f"/api/jobs/{r1.get_json()['id']}/resume")
    assert rf.get_json()["state"] == "failed"

    # 失败单不再占区；r2 正常跑完后，排队单按原规则接手出分
    monkeypatch.undo()
    client.post(f"/api/jobs/{r2.get_json()['id']}/resume")
    rdone = client.post(f"/api/jobs/{rq.get_json()['id']}/resume")
    done = rdone.get_json()
    assert done["state"] == "done" and len(done["scores"]) == 9
    np.testing.assert_allclose(
        done["scores"], score_standalone(np.arange(9, dtype=np.float64))
    )
    assert client.get("/api/status").get_json()["used_bytes"] == 0


def test_failed_jobs_are_cleared_by_clear_endpoint(client, monkeypatch):
    r = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    jid = r.get_json()["id"]

    def boom(*_a, **_k):
        raise model.ScoringError("x")

    monkeypatch.setattr(model, "score_in_workspace", boom)
    client.post(f"/api/jobs/{jid}/resume")
    client.post("/api/clear")
    assert client.get("/api/status").get_json()["jobs"] == []


def test_extreme_finite_row_scores_match_standalone(client):
    # 同号极大值：极端但结果有限，暂停/继续照常且逐列一致
    row = [1.7e308] * 4
    r = client.post("/api/jobs", json={"row": row})
    assert r.status_code == 201 and r.get_json()["state"] == "ready"
    done = client.post(f"/api/jobs/{r.get_json()['id']}/resume").get_json()
    assert done["state"] == "done"
    np.testing.assert_allclose(
        done["scores"], score_standalone(np.array(row)), rtol=1e-12, atol=1e-12
    )
