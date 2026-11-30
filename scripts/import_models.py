"""Проверка целостности и офлайн-загрузки локальных моделей (NFR-4).

Запуск: python scripts/import_models.py [--config config.yaml] [--models-dir models] [--skip-hash] [--skip-load]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import AppConfig, load_config  # noqa: E402

TARGET_MODEL = "qwen3.5:9b"
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

failures: list[str] = []


def ok(msg: str) -> None:
    print(f"[OK]   {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"[FAIL] {msg}")


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def blob_hex(name: str) -> str | None:
    for prefix in ("sha256-", "sha256:"):
        if name.startswith(prefix):
            return name[len(prefix):].lower()
    return None


def check_dirs(models_dir: Path) -> tuple[Path, Path, Path]:
    ckpt = models_dir / "checkpoints"
    blobs = models_dir / "ollama" / "blobs"
    manifests = models_dir / "ollama" / "manifests"
    for p in (ckpt, models_dir / "ollama", blobs, manifests):
        (ok if p.is_dir() else fail)(f"каталог {p}" if p.is_dir() else f"отсутствует каталог {p}")
    return ckpt, blobs, manifests


def check_blobs(blobs_dir: Path, skip_hash: bool) -> set[str]:
    verified: set[str] = set()
    if not blobs_dir.is_dir():
        return verified
    for path in sorted(blobs_dir.iterdir()):
        if not path.is_file():
            continue
        if "partial" in path.name:
            fail(f"неполная загрузка: {path.name}")
            continue
        expected = blob_hex(path.name)
        if expected is None:
            warn(f"файл с нестандартным именем пропущен: {path.name}")
            continue
        if skip_hash:
            verified.add(expected)
            continue
        actual = sha256_file(path)
        if actual == expected:
            verified.add(expected)
            ok(f"SHA-256 блоба {path.name[:20]}… ({path.stat().st_size / 1e6:.1f} МБ)")
        else:
            fail(f"SHA-256 не совпал: {path.name} (факт {actual[:12]}…)")
    return verified


def _digest_hex(digest: str) -> str:
    return digest.split(":", 1)[-1].replace("sha256-", "").lower()


def find_target_manifest(manifests_dir: Path, model: str) -> Path | None:
    name, _, tag = model.partition(":")
    for path in manifests_dir.rglob("*"):
        if path.is_file() and path.name == tag and name in path.parent.parts:
            return path
    return None


def check_manifest(manifests_dir: Path, verified: set[str], model: str) -> None:
    if not manifests_dir.is_dir():
        return
    path = find_target_manifest(manifests_dir, model)
    if path is None:
        fail(f"манифест {model} не найден в {manifests_dir}")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        fail(f"манифест {path} не читается: {exc}")
        return
    entries = []
    if isinstance(data.get("config"), dict):
        entries.append(("config", data["config"]))
    entries.extend(("layer", layer) for layer in data.get("layers", []) if isinstance(layer, dict))
    if not entries or "config" not in data or not data.get("layers"):
        fail(f"манифест {model}: отсутствуют config и/или layers")
        return
    missing = [(kind, e.get("digest", "?")) for kind, e in entries if _digest_hex(e.get("digest", "")) not in verified]
    if missing:
        for kind, digest in missing:
            fail(f"манифест {model}: нет проверенного блоба для {kind} {digest}")
    else:
        ok(f"манифест {model}: config + {len(entries) - 1} layers присутствуют среди проверенных блобов")


def set_offline_env() -> None:
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value
    ok("HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1")


def check_hf_models(cfg: AppConfig, ckpt_dir: Path) -> None:
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except ImportError as exc:
        fail(f"sentence-transformers не установлен: {exc}")
        return
    embedders = [cfg.models.embedder_path]
    rubert = ckpt_dir / "cointegrated_rubert-tiny2"
    if rubert.is_dir() and str(rubert) != cfg.models.embedder_path:
        embedders.append(str(rubert))
    for path in embedders:
        try:
            SentenceTransformer(path, device="cpu", local_files_only=True)
            ok(f"SentenceTransformer загружен офлайн: {path}")
        except Exception as exc:  # noqa: BLE001
            fail(f"SentenceTransformer {path}: {type(exc).__name__}: {exc}")
    try:
        CrossEncoder(cfg.models.reranker_path, device="cpu", local_files_only=True)
        ok(f"CrossEncoder загружен офлайн: {cfg.models.reranker_path}")
    except Exception as exc:  # noqa: BLE001
        fail(f"CrossEncoder {cfg.models.reranker_path}: {type(exc).__name__}: {exc}")


def check_ollama(base_url: str, model: str) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.rstrip("/") + "/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        warn(f"Ollama недоступен по {base_url}: проверка /api/tags пропущена")
        return
    names = {m.get("name") or m.get("model") for m in data.get("models", [])}
    if model in names:
        ok(f"Ollama видит {model}")
    else:
        fail(f"Ollama запущен, но {model} отсутствует (OLLAMA_MODELS задан для ollama serve?). Есть: {sorted(n for n in names if n)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--model", default=TARGET_MODEL)
    ap.add_argument("--skip-hash", action="store_true")
    ap.add_argument("--skip-load", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for attr in ("embedder_path", "reranker_path"):
        p = Path(getattr(cfg.models, attr))
        if not p.is_absolute():
            setattr(cfg.models, attr, str(ROOT / p))

    ckpt, blobs, manifests = check_dirs(Path(args.models_dir))
    verified = check_blobs(blobs, args.skip_hash)
    check_manifest(manifests, verified, args.model)
    set_offline_env()
    if not args.skip_load:
        check_hf_models(cfg, ckpt)
    check_ollama(cfg.models.ollama_base_url, args.model)

    print(f"\nИтог: {'ОШИБКИ: ' + str(len(failures)) if failures else 'все проверки пройдены'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
