"""Read the same protected voiceprint format as Recorder's Go Runtime."""

import base64
import os
import stat
from pathlib import Path


VOICEPRINT_ENCODING = "aesgcm_l2_f32le_v1"
VOICEPRINT_VECTOR_BYTES = 192 * 4
GCM_NONCE_BYTES = 12
GCM_TAG_BYTES = 16


def decode_base64(value):
    encoded = value.replace("\r", "").replace("\n", "")
    decoded = base64.b64decode(encoded, validate=True)
    if base64.b64encode(decoded).decode("ascii") != encoded:
        raise ValueError("non-canonical base64")
    return decoded


def read_voiceprint_key(data, external_key):
    if external_key is not None:
        try:
            value = decode_base64(external_key.strip())
        except ValueError:
            return None
        return value if len(value) == 32 else None
    key = data / ".voiceprint-key"
    try:
        fd = os.open(key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_size != 32 or stat.S_IMODE(meta.st_mode) != 0o600:
                return None
            value = stream.read(33)
            return value if len(value) == 32 else None
    except OSError:
        return None


def external_voiceprint_key():
    key = os.environ.get("RECORDER_VOICEPRINT_KEY", "").strip() or None
    path = os.environ.get("RECORDER_VOICEPRINT_KEY_FILE", "").strip()
    if key is not None and path:
        raise ValueError("请只配置一种声纹密钥来源。")
    if path:
        try:
            key = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            raise ValueError("无法读取配置的声纹密钥。") from None
    return key


class VoiceprintVault:
    def __init__(self, key):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not hasattr(AESGCM, "decrypt_into"):
            raise ImportError("AES-GCM verification requires decrypt_into")
        self.box = AESGCM(key)

    def decrypt_into(self, tenant, enrollment, encoded, vector):
        from cryptography.exceptions import InvalidTag

        if not all(isinstance(value, str) and value for value in (tenant, enrollment, encoded)):
            raise ValueError("无效的已登记声纹。")
        sealed = decode_base64(encoded)
        if len(sealed) != GCM_NONCE_BYTES + VOICEPRINT_VECTOR_BYTES + GCM_TAG_BYTES:
            raise ValueError("无效的已登记声纹。")
        scope = f"recorder-voiceprint-v1\0{tenant}\0{enrollment}".encode("utf-8")
        try:
            self.box.decrypt_into(sealed[:GCM_NONCE_BYTES], sealed[GCM_NONCE_BYTES:], scope, vector)
        except InvalidTag:
            raise ValueError("已登记声纹无法通过认证。") from None
