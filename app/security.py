from __future__ import annotations

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer


class DownloadTokenError(ValueError):
    pass


class DownloadSigner:
    def __init__(self, secret: str, ttl_seconds: int, *, salt: str = "line-ai-notebook"):
        # r107: the card thumbnails sign with their own salt, so their long
        # lived links and the 10-minute download links never open each other.
        self.serializer = URLSafeTimedSerializer(secret_key=secret, salt=salt)
        self.ttl_seconds = ttl_seconds

    def create(self, note_id: int, user_id: str) -> str:
        return self.serializer.dumps({"note_id": note_id, "user_id": user_id})

    def verify(self, token: str) -> dict[str, int | str]:
        try:
            payload = self.serializer.loads(token, max_age=self.ttl_seconds)
        except SignatureExpired as error:
            raise DownloadTokenError("下載連結已過期") from error
        except BadSignature as error:
            raise DownloadTokenError("下載連結無效") from error
        if not isinstance(payload, dict):
            raise DownloadTokenError("下載資料格式錯誤")
        note_id = payload.get("note_id")
        user_id = payload.get("user_id")
        if not isinstance(note_id, int) or not isinstance(user_id, str):
            raise DownloadTokenError("下載資料缺少必要欄位")
        return {"note_id": note_id, "user_id": user_id}

