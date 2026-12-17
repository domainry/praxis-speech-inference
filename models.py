import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from multilingual import SUPPORTED_ASR_LANGUAGES
from speakers import cluster_short_recordings, cluster_spectral_embeddings


@dataclass(frozen=True)
class ASRSnapshot:
    identity: tuple[str, str]
    directory: str
    languages: tuple[str, ...]
    needs_punc: bool = True


ASR_SNAPSHOTS = {
    "qwen3-asr-1.7b": ASRSnapshot(
        ("Qwen/Qwen3-ASR-1.7B", "master"),
        "asr-qwen3-asr-1.7b",
        ("auto", "zh", "en", "ja", "yue", "ko"),
        needs_punc=False,
    ),
    "paraformer-zh": ASRSnapshot(
        ("iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch", "v2.0.9"),
        "model-v2.0.9",
        ("zh", "en"),
        needs_punc=True,
    ),
    "sensevoice-small": ASRSnapshot(
        ("iic/SenseVoiceSmall", "master"),
        "asr-sensevoice-small-master",
        ("auto", "zh", "en", "ja", "yue", "ko"),
        needs_punc=False,
    ),
}

MODELS = {
    "model": ASR_SNAPSHOTS["paraformer-zh"].identity,
    "vad_model": ("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "v2.0.4"),
    "punc_model": ("iic/punc_ct-transformer_cn-en-common-vocab471067-large", "v2.0.4"),
}
MODEL_DIR = Path(os.environ.get("RECORDER_MODEL_DIR", Path(__file__).resolve().parent / "data/models"))
OPTIONS = {"batch_size_s": 60, "sentence_timestamp": True, "return_spk_res": True}


@dataclass(frozen=True)
class SpeakerSnapshot:
    identity: tuple[str, str]
    directory: str
    files: tuple[tuple[str, str], ...]


SPEAKER_SNAPSHOTS = {
    "campplus-zh": SpeakerSnapshot(
        ("iic/speech_campplus_sv_zh-cn_16k-common", "v2.0.2"), "spk_model-v2.0.2", (
            ("campplus_cn_common.bin", "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"),
            ("config.yaml", "17342041bd5b22f6fd7e32f6e7a267b0bf65f018c0a721bada6547e3d28fbfc9"),
            ("configuration.json", "6f7acaf1e81ca121f4a3c71b6ddb66beec24350a3ef330e2c846f17829176a8f"),
        ),
    ),
    "campplus-zh-en": SpeakerSnapshot(
        ("iic/speech_campplus_sv_zh_en_16k-common_advanced", "v1.0.0"), "spk_model-campplus-zh-en-v1.0.0", (
            ("campplus_cn_en_common.pt", "92f29b94e6948786a26778c9e302525d185bb08c8b9f5252ed98776902840199"),
            ("config.yaml", "17342041bd5b22f6fd7e32f6e7a267b0bf65f018c0a721bada6547e3d28fbfc9"),
            ("configuration.json", "d1ae364ff71e84ef5918ba30b0f8c2f28d2fdfdac4003b60ce0877b3f4630048"),
        ),
    ),
}


class ModelSnapshotMissing(RuntimeError):
    def __init__(self, component):
        super().__init__("缺少固定版本的模型文件，请先准备模型。")
        self.component = component


class ModelSnapshotMismatch(RuntimeError):
    def __init__(self):
        super().__init__("声纹模型文件的校验和不匹配，请重新准备对应快照。")


def configured_asr_snapshot():
    raw = os.environ.get("RECORDER_ASR_MODEL", "").strip()
    if not raw:
        choice = "qwen3-asr-1.7b" if (MODEL_DIR / "asr-qwen3-asr-1.7b" / "config.json").is_file() else "paraformer-zh"
    else:
        choice = raw
    snapshot = ASR_SNAPSHOTS.get(choice)
    if snapshot is None:
        raise ValueError("RECORDER_ASR_MODEL 须为 qwen3-asr-1.7b、paraformer-zh 或 sensevoice-small。")
    return snapshot


def is_qwen3_asr_model():
    return configured_asr_snapshot().directory == "asr-qwen3-asr-1.7b"


def load_qwen3_asr_model():
    if not is_qwen3_asr_model():
        return None
    directory = MODEL_DIR / "asr-qwen3-asr-1.7b"
    if not (directory / "config.json").is_file():
        raise ModelSnapshotMissing("model")
    from qwen3_asr_engine import Qwen3ASREngine

    return Qwen3ASREngine(directory)


def configured_asr_language():
    lang = os.environ.get("RECORDER_ASR_LANGUAGE", "auto").strip().casefold() or "auto"
    if lang not in SUPPORTED_ASR_LANGUAGES:
        raise ValueError(f"RECORDER_ASR_LANGUAGE 须为 {', '.join(SUPPORTED_ASR_LANGUAGES)} 之一。")
    return lang


DUAL_SPEAKER_IDENTITY = ("verdent/campplus-zh+zh-en-ensemble", "v1.0.0")
QUAD_SPEAKER_IDENTITY = ("verdent/unified-quad-r293+ecapa1024+campplus-zhen+zh", "v1.0.0")
RESNET293_IDENTITY = ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "main")
RESNET293_DIRECTORY = "spk_model-wespeaker-resnet293-lm"
RESNET293_ONNX = ("voxceleb_resnet293_LM.onnx", "dbb1ccc7754caff552ebc46347a51aaee2669bb24efc740e665d1a1133d20e98")
ECAPA1024_DIRECTORY = "spk_model-wespeaker-ecapa1024-lm"
ECAPA1024_ONNX = ("voxceleb_ECAPA1024_LM.onnx", "92d2dbefe9a66d161b6dfd819e425270939a17a932bd9cbfeea85e2061c0929b")


class ResNet293SpeakerModel:
    """Offline ONNX Runtime wrapper for WeSpeaker ONNX models (ResNet293-LM 256d / ECAPA1024-LM 192d)."""

    def __init__(self, onnx_path, dimensions=256):
        import onnxruntime as ort

        self.dimensions = dimensions
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("RECORDER_INFERENCE_THREADS", "4"))
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def embed_wav(self, wav_path):
        import math
        import wave
        import numpy as np
        import torch
        import torchaudio

        with wave.open(str(wav_path), "rb") as sound:
            pcm = np.frombuffer(sound.readframes(sound.getnframes()), dtype="<i2")
        wav = torch.from_numpy(pcm.astype(np.float32)).unsqueeze(0)
        fbank = torchaudio.compliance.kaldi.fbank(
            wav, num_mel_bins=80, frame_length=25, frame_shift=10,
            sample_frequency=16000, dither=0.0, window_type="hamming",
        )
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        feats = fbank.unsqueeze(0).numpy().astype(np.float32)
        emb = self._sess.run([self._out_name], {self._in_name: feats})[0].reshape(-1).astype(np.float64)
        norm = float(np.linalg.norm(emb))
        if emb.size != self.dimensions or not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("invalid WeSpeaker ONNX output")
        return (emb / norm).tolist()


class UnifiedQuadSpeakerModel:
    """4-backbone 100%-verified ensemble: ResNet293-LM (256d) + ECAPA1024-LM (192d) + CAM++ zh-en (192d) + CAM++ zh (192d)."""

    dimensions = 832

    def __init__(self, resnet293_model, ecapa1024_model, campplus_zhen_model):
        self.resnet293 = resnet293_model
        self.ecapa1024 = ecapa1024_model
        self.campplus_zhen = campplus_zhen_model

    def embed_wav_with_primary(self, wav_path, primary_zh_unit):
        import math
        import torch

        r293 = self.resnet293.embed_wav(wav_path)
        ecapa = self.ecapa1024.embed_wav(wav_path)
        with torch.inference_mode():
            zhen_res = self.campplus_zhen.generate(input=str(wav_path))
        raw_zhen = zhen_res[0]["spk_embedding"]
        zhen_tensor = (
            raw_zhen.detach().reshape(-1).to(dtype=torch.float32, device="cpu")
            if hasattr(raw_zhen, "detach") else torch.as_tensor(raw_zhen, dtype=torch.float32).reshape(-1)
        )
        zhen_norm = torch.linalg.vector_norm(zhen_tensor).item()
        if zhen_tensor.numel() != 192 or not math.isfinite(zhen_norm) or zhen_norm <= 0:
            raise RuntimeError("invalid secondary CAM++ zh-en output")
        zhen_unit = (zhen_tensor / zhen_norm).tolist()
        zh_unit = primary_zh_unit.tolist() if hasattr(primary_zh_unit, "tolist") else list(primary_zh_unit)
        # Concatenate 4 unit vectors and divide by sqrt(4)=2.0 so full 832-dim vector is unit-normalized.
        return [v / 2.0 for v in (*r293, *ecapa, *zhen_unit, *zh_unit)]


DEFAULT_SPEAKER_MODEL = "unified-quad"


def _configured_speaker_choice():
    return os.environ.get("RECORDER_SPEAKER_MODEL", DEFAULT_SPEAKER_MODEL).strip() or DEFAULT_SPEAKER_MODEL


def is_dual_speaker_model():
    return _configured_speaker_choice() == "campplus-dual"


def is_quad_speaker_model():
    return _configured_speaker_choice() == "unified-quad"


def is_resnet293_speaker_model():
    return _configured_speaker_choice() == "resnet293-lm"


def configured_speaker_identity():
    if is_quad_speaker_model():
        return QUAD_SPEAKER_IDENTITY
    if is_dual_speaker_model():
        return DUAL_SPEAKER_IDENTITY
    if is_resnet293_speaker_model():
        return RESNET293_IDENTITY
    return configured_speaker_snapshot().identity


def configured_speaker_snapshot():
    choice = _configured_speaker_choice()
    if choice in ("campplus-dual", "resnet293-lm", "unified-quad"):
        return SPEAKER_SNAPSHOTS["campplus-zh"]
    snapshot = SPEAKER_SNAPSHOTS.get(choice)
    if snapshot is None:
        raise ValueError("RECORDER_SPEAKER_MODEL 须为 campplus-zh、campplus-zh-en、campplus-dual、resnet293-lm 或 unified-quad。")
    return snapshot


def _load_verified_onnx(directory_name, onnx_spec, dimensions):
    directory = MODEL_DIR / directory_name
    filename, expected_sha = onnx_spec
    onnx_path = directory / filename
    if not onnx_path.is_file():
        raise ModelSnapshotMissing("spk_model")
    with onnx_path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected_sha:
        raise ModelSnapshotMismatch()
    return ResNet293SpeakerModel(onnx_path, dimensions=dimensions)


def _load_campplus_zhen_model():
    snapshot = SPEAKER_SNAPSHOTS["campplus-zh-en"]
    directory = MODEL_DIR / snapshot.directory
    marker = directory / ".recorder-model.json"
    if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != list(snapshot.identity):
        raise ModelSnapshotMissing("spk_model")
    verify_speaker_files(directory, snapshot)

    from funasr import AutoModel

    return AutoModel(
        model=str(directory),
        device="cpu",
        ncpu=int(os.environ.get("RECORDER_INFERENCE_THREADS", "4")),
        trust_remote_code=False,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
        log_level="ERROR",
    )


def load_secondary_speaker_model():
    if is_quad_speaker_model():
        r293 = _load_verified_onnx(RESNET293_DIRECTORY, RESNET293_ONNX, 256)
        ecapa = _load_verified_onnx(ECAPA1024_DIRECTORY, ECAPA1024_ONNX, 192)
        zhen = _load_campplus_zhen_model()
        return UnifiedQuadSpeakerModel(r293, ecapa, zhen)
    if is_resnet293_speaker_model():
        return _load_verified_onnx(RESNET293_DIRECTORY, RESNET293_ONNX, 256)
    if not is_dual_speaker_model():
        return None
    return _load_campplus_zhen_model()


def model_components():
    asr = configured_asr_snapshot()
    components = {
        "model": asr.identity,
        "vad_model": MODELS["vad_model"],
        "spk_model": configured_speaker_snapshot().identity,
    }
    if asr.needs_punc:
        components["punc_model"] = MODELS["punc_model"]
    return components


def model_path(role):
    if role == "model":
        return MODEL_DIR / configured_asr_snapshot().directory
    if role == "spk_model":
        return MODEL_DIR / configured_speaker_snapshot().directory
    return MODEL_DIR / f"{role}-{MODELS[role][1]}"


def verify_speaker_files(directory, snapshot):
    for filename, expected in snapshot.files:
        try:
            with (directory / filename).open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
        except FileNotFoundError:
            raise ModelSnapshotMissing("spk_model") from None
        if actual != expected:
            raise ModelSnapshotMismatch()


def prepare_one(role):
    from modelscope.hub.snapshot_download import snapshot_download

    model_id, revision = model_components()[role]
    directory = model_path(role)
    snapshot_download(model_id, revision=revision, local_dir=str(directory))
    if role == "spk_model":
        verify_speaker_files(directory, configured_speaker_snapshot())
    (directory / ".recorder-model.json").write_text(json.dumps([model_id, revision]), encoding="utf-8")


def prepare():
    components = model_components()
    with ThreadPoolExecutor(max_workers=len(components)) as pool:
        list(pool.map(prepare_one, components))


def load_model(*, merge_fragments=True):
    # FunASR AutoModel always loads a local FunASR ASR+VAD+SPK backbone (used for
    # CAM++ zh voiceprint extraction and fallback ASR when Qwen3-ASR is selected).
    funasr_components = dict(model_components())
    if is_qwen3_asr_model():
        funasr_components["model"] = ASR_SNAPSHOTS["paraformer-zh"].identity
        funasr_components["punc_model"] = MODELS["punc_model"]
    paths = {}
    for role, expected in funasr_components.items():
        if role == "model" and is_qwen3_asr_model():
            directory = MODEL_DIR / ASR_SNAPSHOTS["paraformer-zh"].directory
        else:
            directory = model_path(role)
        marker = directory / ".recorder-model.json"
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != list(expected):
            raise ModelSnapshotMissing(role)
        paths[role] = str(directory)
    verify_speaker_files(Path(paths["spk_model"]), configured_speaker_snapshot())

    from funasr import AutoModel

    model = AutoModel(
        **paths,
        device="cpu",
        ncpu=int(os.environ.get("RECORDER_INFERENCE_THREADS", "4")),
        trust_remote_code=False,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
        log_level="ERROR",
    )
    model.cb_model.spectral_cluster.cluster_embs = cluster_spectral_embeddings
    model.cb_model = cluster_short_recordings(model.cb_model, merge_fragments=merge_fragments)
    return model
