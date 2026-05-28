from pydantic import BaseModel, Field


class Transacao(BaseModel):
    """Dados de uma transação financeira a ser analisada."""

    valor: float = Field(..., gt=0, description="Valor da transação em reais")
    hora: int = Field(..., ge=0, le=23, description="Hora da transação (0–23)")
    parcelas: int = Field(..., ge=1, description="Número de parcelas")
    distancia_media: float = Field(..., ge=0, description="Distância média em km")


class ResultadoAnomalia(BaseModel):
    """Resultado da análise de anomalia para uma transação."""

    anomaly_score: float = Field(..., description="Score de anomalia de 0.0 (normal) a 1.0 (muito anômalo)")
    is_anomaly: bool = Field(..., description="True se o modelo classificou como anomalia")
    risk_level: str = Field(..., description="Nível de risco: baixo, médio ou alto")
    reason: str = Field(..., description="Explicação do motivo da classificação em português")
