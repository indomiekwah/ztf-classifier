"""Client for retrieving ALeRCE's published object classification."""

from __future__ import annotations

import pandas as pd


class AlerceClassificationClient:
    def __init__(self) -> None:
        try:
            from alerce.core import Alerce
        except ImportError as exc:
            raise RuntimeError(
                "Dependency 'alerce' belum terpasang; label ALeRCE tidak tersedia."
            ) from exc
        self.client = Alerce()

    def fetch_class(self, oid: str) -> str | None:
        try:
            objects = self.client.query_objects(
                oid=oid,
                classifier="lc_classifier",
                survey="ztf",
                format="pandas",
            )
        except Exception as exc:
            raise RuntimeError(f"Pengambilan label ALeRCE gagal: {exc}") from exc

        if objects.empty:
            return None
        if "class" not in objects.columns:
            raise RuntimeError("Respons ALeRCE tidak berisi kolom class.")

        value = objects.iloc[0]["class"]
        if pd.isna(value):
            return None
        return str(value).strip()
