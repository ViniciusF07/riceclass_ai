"""Exporta o Pipeline E01 auditado para modelo.pkl com Joblib."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from inferencia import ARQUIVO_MODELO, RAIZ, carregar_modelo

SHA256_ORIGINAL = "b8181caee14ddcba75bf6c5381e245ea06f3fc5a35472e5fa98ebd4d6d3b0407"


def exportar_pkl(pasta):
    origem = (pasta / "modelo.joblib").read_bytes()
    caminho_meta = pasta / "metadata.json"
    metadados = json.loads(caminho_meta.read_text(encoding="utf-8"))
    if sha256(origem).hexdigest() != SHA256_ORIGINAL or metadados["sha256_modelo"] != SHA256_ORIGINAL:
        raise ValueError("O SHA-256 do modelo.joblib não corresponde ao original auditado.")
    if metadados["experimento"] != "E01":
        raise ValueError("Os metadados devem identificar o experimento E01 auditado.")

    modelo = joblib.load(BytesIO(origem))
    with TemporaryDirectory(dir=pasta) as temporario:
        provisoria = Path(temporario)
        pkl = provisoria / ARQUIVO_MODELO
        joblib.dump(modelo, pkl, compress=3)
        metadados["sha256_modelo_pkl"] = sha256(pkl.read_bytes()).hexdigest()
        meta_provisoria = provisoria / caminho_meta.name
        meta_provisoria.write_text(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        carregar_modelo(provisoria)
        pkl.replace(pasta / ARQUIVO_MODELO)
        meta_provisoria.replace(caminho_meta)
    return metadados["sha256_modelo_pkl"]


if __name__ == "__main__":
    print(f"{ARQUIVO_MODELO} · SHA-256 {exportar_pkl(RAIZ / 'modelos')}")
