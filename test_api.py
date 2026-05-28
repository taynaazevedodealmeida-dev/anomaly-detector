"""Testa os 3 endpoints da Anomaly Detector API com saída colorida no terminal."""

import json
import sys

import httpx

# Garante UTF-8 no terminal Windows (necessário para caracteres como ─ ✓ ✗)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_URL = "http://localhost:8000"

# Cores ANSI
VERDE = "\033[92m"
VERMELHO = "\033[91m"
AMARELO = "\033[93m"
AZUL = "\033[94m"
NEGRITO = "\033[1m"
RESET = "\033[0m"

LINHA = "─" * 62


def secao(titulo: str):
    print(f"\n{NEGRITO}{AZUL}[ {titulo} ]{RESET}")
    print(LINHA)


def testar_health():
    secao("HEALTH CHECK")
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=5)
        d = r.json()
    except Exception as e:
        print(f"{VERMELHO}ERRO: API não responde — {e}{RESET}")
        print("  Rode primeiro: uvicorn main:app --reload")
        sys.exit(1)

    cor_status = VERDE if d["status"] == "ok" else VERMELHO
    cor_modelo = VERDE if d["modelo_carregado"] else VERMELHO
    print(f"  Status         : {cor_status}{d['status']}{RESET}")
    print(f"  Modelo carregado: {cor_modelo}{d['modelo_carregado']}{RESET}")
    print(f"  Versão         : {d['versao']}")


def testar_stats():
    secao("ESTATÍSTICAS DO MODELO")
    r = httpx.get(f"{BASE_URL}/stats", timeout=5)
    d = r.json()
    info = d["info_modelo"]
    print(f"  Amostras de treino : {info['n_amostras']}")
    print(f"  Contaminação       : {info['contaminacao'] * 100:.0f}%")
    print(f"  Estimadores        : {info['n_estimadores']}")
    print(f"  Features           : {', '.join(info['features'])}")

    print(f"\n  {NEGRITO}Limites IQR por feature:{RESET}")
    for feat, s in d["limites_iqr"].items():
        print(f"    {feat:<18}: [{s['limite_inferior']:.2f} — {s['limite_superior']:.2f}]")


def testar_predicoes():
    secao("PREDIÇÕES — 5 TRANSAÇÕES")

    with open("dados_treino.json", encoding="utf-8") as f:
        exemplos = json.load(f)

    n_anomalias = 0
    for i, exemplo in enumerate(exemplos, 1):
        descricao = exemplo.get("descricao", f"Transação {i}")
        payload = {k: v for k, v in exemplo.items() if k != "descricao"}

        r = httpx.post(f"{BASE_URL}/predict", json=payload, timeout=5)
        res = r.json()

        if res["is_anomaly"]:
            icone = f"{VERMELHO}✗ ANOMALIA{RESET}"
            cor_score = VERMELHO
            n_anomalias += 1
        else:
            icone = f"{VERDE}✓ NORMAL  {RESET}"
            cor_score = VERDE

        cor_risk = {
            "baixo": VERDE,
            "médio": AMARELO,
            "alto": VERMELHO,
        }.get(res["risk_level"], RESET)

        print(f"\n  {NEGRITO}[{i}] {descricao}{RESET}")
        print(f"      Status  : {icone}")
        print(f"      Score   : {cor_score}{res['anomaly_score']:.4f}{RESET}")
        print(f"      Risco   : {cor_risk}{res['risk_level']}{RESET}")
        print(f"      Motivo  : {res['reason']}")

    print(f"\n  {NEGRITO}Resumo: {n_anomalias} anomalia(s) detectada(s) em {len(exemplos)} transações.{RESET}")


if __name__ == "__main__":
    print(f"\n{NEGRITO}{'=' * 62}{RESET}")
    print(f"{NEGRITO}  ANOMALY DETECTOR — TESTE COMPLETO DA API{RESET}")
    print(f"{NEGRITO}{'=' * 62}{RESET}")

    testar_health()
    testar_stats()
    testar_predicoes()

    print(f"\n{VERDE}{NEGRITO}Testes concluídos com sucesso!{RESET}\n")
