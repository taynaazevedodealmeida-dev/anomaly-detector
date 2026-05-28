# anomaly-detector

## O que este projeto faz
API REST com FastAPI que recebe transações financeiras em JSON e detecta anomalias usando Isolation Forest e estatística IQR. Retorna score de anomalia, classificação de risco e explicação do motivo — sem custo de API externa.

## Problema de negócio que resolve
Fraudes e anomalias em transações financeiras custam bilhões ao setor financeiro brasileiro. Este projeto entrega uma API pronta para consumo que qualquer sistema pode integrar via HTTP para detectar transações suspeitas em tempo real.

## Stack
- Python 3.14
- FastAPI + uvicorn
- scikit-learn (Isolation Forest)
- pandas + numpy
- pydantic (validação de dados)

## Padrões de código
- Comentários em português
- Endpoints documentados com docstrings
- Sempre retornar score, classificação e motivo da anomalia

## Comandos
- Instalar dependências: `pip install -r requirements.txt`
- Rodar API: `uvicorn main:app --reload`
- Testar endpoints: `python test_api.py`
- Docs interativos: http://localhost:8000/docs
