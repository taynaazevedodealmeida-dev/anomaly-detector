from contextlib import asynccontextmanager

from fastapi import FastAPI

from model import AnomalyDetector
from schemas import ResultadoAnomalia, Transacao

detector: AnomalyDetector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega e treina o modelo na inicialização da API."""
    global detector
    detector = AnomalyDetector()
    yield


app = FastAPI(
    title="Anomaly Detector API",
    description="Detecção de anomalias em transações financeiras brasileiras via Isolation Forest.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/predict", response_model=ResultadoAnomalia)
def prever_anomalia(transacao: Transacao):
    """
    Analisa uma transação financeira e retorna o diagnóstico de anomalia.

    Parâmetros de entrada:
    - **valor**: valor da transação em reais (ex: 152.30)
    - **hora**: hora da transação no formato 24h (0–23)
    - **parcelas**: número de parcelas (mínimo 1)
    - **distancia_media**: distância média em km entre o estabelecimento e o cliente

    Retorna:
    - **anomaly_score**: 0.0 (totalmente normal) a 1.0 (altamente anômalo)
    - **is_anomaly**: classificação binária do Isolation Forest
    - **risk_level**: nível de risco (baixo / médio / alto)
    - **reason**: explicação em português do motivo da classificação
    """
    resultado = detector.prever(transacao.model_dump())
    return ResultadoAnomalia(**resultado)


@app.get("/health")
def health():
    """
    Verifica o status da API.

    Retorna se a API está operacional e se o modelo foi carregado com sucesso.
    """
    return {
        "status": "ok",
        "modelo_carregado": detector is not None,
        "versao": "1.0.0",
    }


@app.get("/stats")
def stats():
    """
    Retorna estatísticas do modelo treinado.

    Inclui número de amostras de treino, taxa de contaminação esperada
    e os limites IQR de cada feature usados na explicabilidade.
    """
    return {
        "info_modelo": detector.info,
        "limites_iqr": detector.stats_iqr,
    }
