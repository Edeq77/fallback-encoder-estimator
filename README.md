# Fallback Encoder Estimator

Estymacja przyrostu kąta i odtwarzanie kąta 0-360 stopni uszkodzonego enkodera prawego tylnego koła (`RR`) w 4-kołowym napędzie różnicowym (`FL`, `FR`, `RL`, `RR`).

## Dane wejściowe i wyjście modelu

- wejście: przyrosty kąta z 3 sprawnych enkoderów 12-bitowych (`FL`, `FR`, `RL` w `[deg/krok]` po przejściu przez zero), zadane komendy sterujące (`cmd_linear_mps`, `cmd_angular_rps`, `target_delta_angle_rr_deg`) oraz opcjonalnie wyjścia regulatorów PID sprawnych kół (`pid_u_fl`, `pid_u_fr`, `pid_u_rl`),
- wyjście: estymowany przyrost kąta koła `RR` na krok pętli `50 Hz` (`delta_angle_rr_deg`), z którego odtwarzamy kąt `0-360 deg` przez akumulację modulo oraz prędkość obrotową przez różniczkowanie.

## Struktura projektu

- `src/fallback_estimator/`
  - `types.py`: konfiguracja łazika (`RoverConfig`), profile jazdy (`DriveProfile`), typy awarii (`EncoderFaultType`) i rekord telemetrii (`WheelTelemetryStep`).
  - `pid.py`: dyskretny regulator PID z nasyceniem i anti-windup (`WheelPIDController`) oraz kwantyzacja bitowa kąta 0-360 stopni z bezpiecznym różniczkowaniem przez zero.
  - `synthetic.py`: generator fizyczny z 5 profilami jazdy (`straight_accel`, `sine_slalom`, `pivot_turn`, `stop_and_go`, `reverse_maneuver`), asymetrią osi i poślizgiem w zakręcie, awariami enkoderów (`STUCK_ZERO`, `FROZEN`, `DROPOUT`, `BIAS`) oraz symulacją zamkniętej pętli PID.
  - `dataset.py`: eksport i odczyt CSV przez Pandas, 3 zestawy cech (`F1_encoders_only`, `F2_encoders_cmd`, `F3_full_control`), blokada przecieku danych (`validate_feature_cols`), normalizacja na zbiorze treningowym (`FeatureNormalizer`) i datasety PyTorch (`StepDataset`, `SequenceDataset`).
  - `models.py`: modele PyTorch (`SingleStepMLP`, `WindowMLP`, `RecurrentGRU`).
  - `train.py`: pętla treningowa na GPU/CPU z early stopping i benchmarkiem modeli oraz zestawów cech (`run_benchmark`).
  - `onnx_export.py`: wrapper normalizujący (`NormalizedEstimatorWrapper`), eksport do pliku ONNX (`export_to_onnx`) i weryfikacja zgodności z `onnxruntime`.
  - `visualize.py`: generowanie wykresów diagnostycznych (`300 DPI`) oraz adapter estymatora online do symulacji zamkniętej pętli PID (`make_online_estimator_fn`).
- `scripts/run_pipeline.py`: skrypt CLI uruchamiający generację danych, trening, eksport ONNX i wykresy.
- `assets/plots/`: wygenerowane wykresy diagnostyczne prezentowane w dokumentacji.
- `tests/`: testy jednostkowe i integracyjne (`test_pid.py`, `test_synthetic.py`, `test_dataset.py`, `test_models_and_onnx.py`, `test_visualize_and_pipeline.py`).

## Wyniki benchmarku

Zbiór syntetyczny: 80 epizodów treningowych, 15 walidacyjnych i 15 testowych (po 12 s przy 50 Hz, enkoder 12-bitowy o kroku 0.088 deg, szum 0.05 deg, okno `K = 16` kroków = 0.32 s). Model `RecurrentGRU` na zestawie `F2_encoders_cmd` (3 777 parametrów) uzyskał najniższy błąd na zbiorze walidacyjnym (`test_rmse = 0.0713 deg/krok`, poniżej rozdzielczości 1 bitu enkodera `0.088 deg`) i został wyeksportowany do ONNX (zgodność z `onnxruntime`: `max_abs_diff = 7.15e-07`, czas CPU `0.60 ms` na próbkę).

| Model | Zestaw cech | Parametry | `test_rmse` [deg/krok] | `test_mae` [deg/krok] | `test_max_error` [deg/krok] |
|---|---|---:|---:|---:|---:|
| `RecurrentGRU` | `F2_encoders_cmd` | 3 777 | 0.0713 | 0.0558 | 0.3399 |
| `RecurrentGRU` | `F3_full_control` | 4 161 | 0.0715 | 0.0564 | 0.3026 |
| `WindowMLP` | `F3_full_control` | 11 393 | 0.0733 | 0.0578 | 0.3962 |
| `WindowMLP` | `F2_encoders_cmd` | 7 297 | 0.0768 | 0.0598 | 0.4796 |
| `RecurrentGRU` | `F1_encoders_only` | 3 585 | 0.0810 | 0.0639 | 0.3953 |
| `WindowMLP` | `F1_encoders_only` | 5 249 | 0.0820 | 0.0645 | 0.4098 |
| `SingleStepMLP` | `F3_full_control` | 2 753 | 0.1032 | 0.0816 | 0.4151 |
| `SingleStepMLP` | `F2_encoders_cmd` | 2 497 | 0.1117 | 0.0876 | 0.4689 |
| `SingleStepMLP` | `F1_encoders_only` | 2 369 | 0.1598 | 0.1266 | 0.6525 |
| `Baseline_Copy_FR_to_RR` | `FR_only` | 0 | 0.1604 | 0.1272 | 0.6614 |

## Wykresy

Skrypt `scripts/run_pipeline.py` generuje świeże wykresy PNG (`300 DPI`) w katalogu `outputs/plots/`. Zapisane wyniki poglądowe znajdują się w `assets/plots/`:

### 1. Kwantyzacja bitowa i szum

Porównanie rozdzielczości 8 bitów i 12 bitów oraz wpływu szumu pomiarowego na kąt 0-360 stopni i wyznaczany z niego przyrost na krok.

![Wpływ rozdzielczości bitowej enkodera na pomiar kąta i przyrostu](assets/plots/01_quantization_and_noise.png)

### 2. Odtworzenie kąta i przyrostu po awarii enkodera RR

Odtworzenie kąta 0-360 stopni po awarii `STUCK_ZERO` od `t = 4.0 s` (`MAE = 1.01 deg`), przebieg przyrostów 4 kół w slalomie oraz błąd estymacji przez `RecurrentGRU` na tle kopiowania `FR -> RR`.

![Odtworzenie kąta i przyrostu uszkodzonego enkodera RR](assets/plots/02_wheel_estimation_comparison.png)

### 3. Uproszczona pętla PID po awarii STUCK_ZERO

Zachowanie uproszczonego regulatora PID w pętli zamkniętej przy zasileniu prędkością z różniczki estymowanego kąta: ślepy PID wpada w nasycenie `+1.0`, natomiast PID wsparty estymatorem utrzymuje zadaną trajektorię koła `RR`.

![Zamknięta pętla PID po awarii STUCK_ZERO](assets/plots/03_closed_loop_pid_recovery.png)

### 4. Benchmark architektur, zestawów cech i krzywe uczenia

Zestawienie `test_rmse` `[deg/krok]` dla wszystkich architektur i zestawów cech na tle linii bazowej `FR -> RR` i kroku 12-bitowego `0.088 deg` oraz krzywe uczenia z punktem early stopping.

![Benchmark modeli i przebieg treningu](assets/plots/04_benchmark_features_and_models.png)

## Uruchomienie

Środowisko jest skonfigurowane pod Pythona 3.12 (`uv`) oraz PyTorch z CUDA (`cu128`, z fallbackiem na CPU).

```powershell
uv sync
uv run python scripts/run_pipeline.py
uv run python scripts/run_pipeline.py --plots-only
uv run ruff check .
uv run pytest -v
```
