import json
import os

from pareto_infer.gpu import GpuLink, link_from_env, load_dotenv, ssh_from_vast_payload
from pareto_infer.vast import ensure_vast, pick_offer, release_vast


def test_dotenv_does_not_override_the_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("PARETO_GPU_PROVIDER=vast\nVAST_INSTANCE_ID=42\n")
    monkeypatch.setenv("PARETO_GPU_PROVIDER", "local")
    monkeypatch.delenv("VAST_INSTANCE_ID", raising=False)
    load_dotenv(tmp_path / ".env")
    try:
        assert os.environ["PARETO_GPU_PROVIDER"] == "local"
        assert os.environ["VAST_INSTANCE_ID"] == "42"
    finally:
        os.environ.pop("VAST_INSTANCE_ID", None)


def test_ssh_command_includes_the_tunnel_and_the_key():
    link = GpuLink("ssh", "1.2.3.4", 2222, "root", "~/.ssh/id_ed25519", "", "0", [])
    argv = link.ssh_argv(["nvidia-smi", "-L"], tunnel_port=8000)
    assert argv[0] == "ssh"
    assert "8000:127.0.0.1:8000" in argv
    assert "root@1.2.3.4" in argv
    assert "nvidia-smi -L" in argv[-1]
    assert "/root/.pareto-env" in argv[-1]


def test_vast_payload_picks_the_requested_instance():
    payload = {"instances": [{"id": 7, "ssh_host": "ssh.vast.ai", "ssh_port": 12345}, {"id": 8, "ssh_host": "other"}]}
    host, port = ssh_from_vast_payload(payload, "7")
    assert host == "ssh.vast.ai"
    assert port == 12345


def test_link_from_env_defaults_to_local(monkeypatch):
    monkeypatch.delenv("PARETO_GPU_PROVIDER", raising=False)
    monkeypatch.delenv("PARETO_SSH_HOST", raising=False)
    link = link_from_env()
    assert link.provider == "local"
    assert link.remote is False


def test_pick_offer_stays_under_the_price_cap():
    offers = [
        {"id": 1, "dph_total": 2.0, "gpu_name": "RTX 4090"},
        {"id": 2, "dph_total": 0.4, "gpu_name": "RTX 4090"},
    ]
    assert pick_offer(offers, 1.5)["id"] == 2


class _Response:
    def __init__(self, body: str):
        self._body = body.encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Vast:
    def __init__(self):
        self.calls: list[tuple[str, str, bytes | None]] = []

    def __call__(self, request, timeout=60):
        self.calls.append((request.method, request.full_url, request.data))
        url = request.full_url
        if url.endswith("/bundles/"):
            body = json.dumps({"offers": [{"id": 1, "dph_total": 3, "gpu_name": "RTX 4090"}, {"id": 2, "dph_total": 0.44, "gpu_name": "RTX 4090"}]})
        elif "/asks/" in url:
            body = json.dumps({"success": True, "new_contract": 99})
        elif url.endswith("/ssh/"):
            body = json.dumps({"success": True})
        elif request.method == "DELETE":
            body = json.dumps({"success": True})
        else:
            body = json.dumps({"instances": [{"id": 99, "ssh_host": "ssh.vast.ai", "ssh_port": 2222, "actual_status": "running"}]})
        return _Response(body)


def test_gpu_up_rents_under_the_cap_and_down_destroys_it(tmp_path, monkeypatch):
    monkeypatch.setenv("VAST_API_KEY", "test-key")
    monkeypatch.setenv("VAST_MAX_DPH", "1.50")
    monkeypatch.setenv("VAST_GPU_NAME", "RTX 4090")
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("PARETO_GPU_PROVIDER", "vast")
    monkeypatch.delenv("VAST_INSTANCE_ID", raising=False)
    monkeypatch.delenv("PARETO_SSH_HOST", raising=False)
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA comment\n")
    monkeypatch.setenv("PARETO_SSH_KEY", str(tmp_path / "id"))
    (tmp_path / ".env").write_text("VAST_API_KEY=test-key\nSECRET=s3cret\n")
    fake = _Vast()
    session = ensure_vast(tmp_path, opener=fake, probe=lambda _link: None, sleeper=lambda _seconds: None)
    assert session.instance_id == "99"
    assert session.created is True
    assert session.dph == 0.44
    put = next(call for call in fake.calls if call[0] == "PUT")
    assert put[1].endswith("/asks/2/")
    assert b"test-key" not in (put[2] or b"")
    listed = next(call for call in fake.calls if call[0] == "GET")
    assert "/api/v1/instances/" in listed[1]
    text = (tmp_path / ".env").read_text()
    assert "SECRET=s3cret" in text
    assert "VAST_INSTANCE_ID=99" in text
    message = release_vast(tmp_path, opener=fake, force=True)
    assert message == "destroyed vast instance 99"
    assert any(call[0] == "DELETE" and call[1].endswith("/instances/99/") for call in fake.calls)
    assert "VAST_INSTANCE_ID=\n" in (tmp_path / ".env").read_text() or "VAST_INSTANCE_ID=" in (tmp_path / ".env").read_text()
    assert "SECRET=s3cret" in (tmp_path / ".env").read_text()


def test_instance_above_confirmed_hourly_cap_is_deleted(tmp_path, monkeypatch):
    import pytest

    class RepricedVast(_Vast):
        def __call__(self, request, timeout=60):
            response = super().__call__(request, timeout)
            if request.method != "GET":
                return response
            body = json.loads(response.read())
            body["instances"][0]["dph_total"] = 1.51
            return _Response(json.dumps(body))

    monkeypatch.setenv("VAST_API_KEY", "test-key")
    monkeypatch.setenv("VAST_MAX_DPH", "1.50")
    monkeypatch.setenv("VAST_GEOLOCATION", "")
    monkeypatch.setenv("PARETO_GPU_PROVIDER", "vast")
    monkeypatch.delenv("VAST_INSTANCE_ID", raising=False)
    monkeypatch.delenv("PARETO_SSH_HOST", raising=False)
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA comment\n")
    monkeypatch.setenv("PARETO_SSH_KEY", str(tmp_path / "id"))
    fake = RepricedVast()

    with pytest.raises(RuntimeError, match="above the \\$1.50/hr cap"):
        ensure_vast(tmp_path, opener=fake, sleeper=lambda _seconds: None)

    assert any(method == "DELETE" and url.endswith("/instances/99/") for method, url, _ in fake.calls)
    assert not (tmp_path / ".pareto" / "gpu.json").exists()


def test_server_lease_terminates_the_serving_group(tmp_path):
    import subprocess
    import sys
    import time

    from pareto_infer.gpu import _START_SERVER, _STOP_SERVER

    lease = tmp_path / "server.pid"
    with subprocess.Popen(
        [sys.executable, "-c", _START_SERVER, str(lease), "0", "",
         sys.executable, "-c", "import time; time.sleep(30)"]
    ) as launcher:
        deadline = time.monotonic() + 5
        while not lease.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert lease.is_file()
        subprocess.run([sys.executable, "-c", _STOP_SERVER, str(lease)], check=True, timeout=5)
        assert launcher.wait(timeout=5) != 0
        assert not lease.exists()
