import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES = ["valor", "hora", "parcelas", "distancia_media"]


class AnomalyDetector:
    """Detector de anomalias usando Isolation Forest + explicabilidade por IQR."""

    def __init__(self):
        self.modelo: IsolationForest = None
        self.scaler: StandardScaler = None
        self.stats_iqr: dict = {}
        self.info: dict = {}
        self._treinar()

    def _gerar_dataset(self) -> pd.DataFrame:
        """Gera 1000 transações sintéticas brasileiras: 900 normais + 100 anomalias."""
        np.random.seed(42)

        # Transações normais — padrão de compras cotidianas
        normais = pd.DataFrame({
            "valor": np.random.lognormal(mean=5.0, sigma=0.8, size=900),  # mediana ~R$148
            "hora": np.random.randint(8, 23, size=900),
            "parcelas": np.random.randint(1, 13, size=900),
            "distancia_media": np.clip(np.random.exponential(scale=20, size=900), 0, 200),
        })

        # Anomalias intencionais: valores absurdos, horários suspeitos, distâncias impossíveis
        rng = np.random.RandomState(99)
        anomalias = pd.DataFrame({
            "valor": np.concatenate([
                rng.uniform(10_000, 50_000, size=50),  # valores absurdamente altos
                rng.uniform(0.01, 0.10, size=50),       # valores irrisórios (fraude de centavos)
            ]),
            "hora": rng.randint(0, 5, size=100),        # madrugada (0h–4h)
            "parcelas": rng.randint(24, 61, size=100),  # 24–60 parcelas
            "distancia_media": rng.uniform(500, 2_000, size=100),  # distância impossível
        })

        return pd.concat([normais, anomalias], ignore_index=True)

    def _treinar(self):
        """Treina o modelo e calcula limites IQR por feature para explicabilidade."""
        df = self._gerar_dataset()
        X = df[FEATURES].values

        self.scaler = StandardScaler()
        X_norm = self.scaler.fit_transform(X)

        self.modelo = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
        self.modelo.fit(X_norm)

        for col in FEATURES:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            self.stats_iqr[col] = {
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "limite_inferior": round(q1 - 1.5 * iqr, 4),
                "limite_superior": round(q3 + 1.5 * iqr, 4),
                "media": round(df[col].mean(), 4),
                "mediana": round(df[col].median(), 4),
            }

        self.info = {
            "n_amostras": len(df),
            "contaminacao": 0.1,
            "n_estimadores": 100,
            "features": FEATURES,
        }

    def prever(self, transacao: dict) -> dict:
        """
        Analisa uma transação e retorna score de anomalia, classificação e motivo.

        Args:
            transacao: dicionário com as 4 features (valor, hora, parcelas, distancia_media)

        Returns:
            dict com anomaly_score, is_anomaly, risk_level e reason
        """
        X = np.array([[transacao[f] for f in FEATURES]])
        X_norm = self.scaler.transform(X)

        # decision_function: positivo = normal, negativo = anomalia
        score_bruto = float(self.modelo.decision_function(X_norm)[0])
        predicao = int(self.modelo.predict(X_norm)[0])  # -1 = anomalia, 1 = normal

        # Normaliza para 0–1 onde 1 = mais anômalo
        anomaly_score = round(max(0.0, min(1.0, 0.5 - score_bruto)), 4)

        is_anomaly = predicao == -1

        if anomaly_score < 0.4:
            risk_level = "baixo"
        elif anomaly_score < 0.65:
            risk_level = "médio"
        else:
            risk_level = "alto"

        return {
            "anomaly_score": anomaly_score,
            "is_anomaly": is_anomaly,
            "risk_level": risk_level,
            "reason": self._explicar(transacao, is_anomaly),
        }

    def _explicar(self, transacao: dict, is_anomaly: bool) -> str:
        """Gera explicação em português baseada em quais features estão fora do IQR."""
        if not is_anomaly:
            return "Transação dentro dos padrões normais"

        motivos = []

        for feature in FEATURES:
            valor = transacao[feature]
            s = self.stats_iqr[feature]
            lo, hi = s["limite_inferior"], s["limite_superior"]

            if valor < lo or valor > hi:
                if feature == "valor":
                    motivos.append(
                        f"valor R${valor:,.2f} fora do padrão (limite: R${max(0, lo):,.2f}–R${hi:,.2f})"
                    )
                elif feature == "hora":
                    motivos.append(
                        f"horário suspeito ({int(valor)}h — esperado entre {int(max(0, lo))}h e {int(hi)}h)"
                    )
                elif feature == "parcelas":
                    motivos.append(
                        f"número de parcelas incomum ({int(valor)}x — padrão até {int(hi)}x)"
                    )
                elif feature == "distancia_media":
                    motivos.append(
                        f"distância atípica ({valor:.0f}km — limite normal: {hi:.0f}km)"
                    )

        if not motivos:
            return "Combinação de características suspeitas detectada pelo modelo"

        return "Anomalia detectada: " + "; ".join(motivos)
