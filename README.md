# Anomaly Detector API

API REST de detecção de anomalias em transações financeiras brasileiras, construída com FastAPI e Isolation Forest. Sem custo de API externa — tudo roda localmente.

---

## O problema de negócio

Fraudes em transações financeiras custam bilhões ao setor financeiro brasileiro todo ano. Identificar uma transação suspeita em tempo real — antes de aprová-la — exige um modelo capaz de reconhecer padrões anômalos sem depender de regras manuais.

Este projeto entrega uma API pronta para consumo via HTTP. Qualquer sistema envia os dados de uma transação e recebe de volta:

- um **score numérico** de anomalia (0 = totalmente normal, 1 = altamente suspeito)
- uma **classificação binária** (é ou não é anomalia)
- o **nível de risco** (baixo / médio / alto)
- a **explicação em português** do motivo — qual característica da transação disparou o alerta

---

## Como funciona

O modelo é treinado na inicialização da API com um dataset sintético de **1.000 transações financeiras brasileiras** (900 normais + 100 anomalias injetadas propositalmente).

Cada transação é descrita por 4 features:

| Feature | Descrição | Padrão normal |
|---|---|---|
| `valor` | Valor da transação em reais | R$ 10 – R$ 549 |
| `hora` | Hora do dia (0–23) | 8h – 22h |
| `parcelas` | Número de parcelas | 1 – 19x |
| `distancia_media` | Distância entre cliente e estabelecimento (km) | até 78 km |

**Pipeline de detecção:**

1. `StandardScaler` normaliza as features
2. `IsolationForest` (scikit-learn, 100 estimadores, contaminação 10%) classifica a transação
3. O score bruto é normalizado para o intervalo 0–1
4. A explicação é gerada comparando cada feature contra os limites IQR do dataset de treino

---

## Endpoints

### `POST /predict`
Analisa uma transação e retorna o diagnóstico completo.

**Request:**
```json
{
  "valor": 28500.00,
  "hora": 2,
  "parcelas": 48,
  "distancia_media": 950.0
}
```

**Response:**
```json
{
  "anomaly_score": 0.5604,
  "is_anomaly": true,
  "risk_level": "médio",
  "reason": "Anomalia detectada: valor R$28.500,00 fora do padrão (limite: R$0,00–R$548,73); número de parcelas incomum (48x — padrão até 19x); distância atípica (950km — limite normal: 78km)"
}
```

---

### `GET /health`
Verifica se a API está operacional e o modelo carregado.

**Response:**
```json
{
  "status": "ok",
  "modelo_carregado": true,
  "versao": "1.0.0"
}
```

---

### `GET /stats`
Retorna as estatísticas do modelo treinado: número de amostras, contaminação e limites IQR por feature.

**Response (resumido):**
```json
{
  "info_modelo": {
    "n_amostras": 1000,
    "contaminacao": 0.1,
    "n_estimadores": 100,
    "features": ["valor", "hora", "parcelas", "distancia_media"]
  },
  "limites_iqr": {
    "valor":          { "limite_inferior": -199.35, "limite_superior": 548.73 },
    "hora":           { "limite_inferior":   -3.50,  "limite_superior":  32.50 },
    "parcelas":       { "limite_inferior":   -5.00,  "limite_superior":  19.00 },
    "distancia_media":{ "limite_inferior":  -36.33,  "limite_superior":  78.25 }
  }
}
```

---

## Predições reais — execução de teste

Resultado gerado por `python test_api.py` com os 5 exemplos de `dados_treino.json`:

| # | Transação | Status | Score | Risco | Motivo |
|---|---|---|---|---|---|
| 1 | Supermercado — R$ 152,30 · 14h · 1x · 4 km | ✅ Normal | 0.3547 | baixo | Transação dentro dos padrões normais |
| 2 | Eletrônico — R$ 899,90 · 10h · 12x · 8 km | ✅ Normal | 0.4192 | médio | Transação dentro dos padrões normais |
| 3 | R$ 28.500 · 2h · 48x · 950 km | 🚨 Anomalia | 0.5604 | médio | Valor absurdo; 48 parcelas; distância de 950 km |
| 4 | R$ 210,00 · 3h · 2x · 12 km | ✅ Normal | 0.3805 | baixo | Transação dentro dos padrões normais |
| 5 | R$ 6.300 · 23h · 36x · 310 km | 🚨 Anomalia | 0.5961 | médio | Valor alto; 36 parcelas; distância de 310 km |

> A transação 4 (madrugada isolada) é classificada como normal intencionalmente: o Isolation Forest aprende que uma única feature suspeita, sem combinação com outras, não configura anomalia. Isso reduz falsos positivos.

---

## Stack

- **Python 3.14**
- **FastAPI** + **uvicorn** — servidor ASGI
- **scikit-learn** — Isolation Forest
- **pandas** + **numpy** — geração e manipulação do dataset
- **pydantic** — validação dos dados de entrada
- **httpx** — cliente HTTP nos testes

---

## Como rodar

```bash
pip install -r requirements.txt
uvicorn main:app --reload
python test_api.py
```

A documentação interativa (Swagger) fica disponível em `http://localhost:8000/docs` assim que o servidor sobe.
