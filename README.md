# Fallback Encoder Estimator (KNR PW, Rekrutacja 26Z)

Projekt rekrutacyjny w Dziale Autonomii sekcji KNR Rover Team.

## Cel projektu
Estymacja prędkości obrotowej i przyrostu kąta uszkodzonego enkodera prawego tylnego koła (`RR`) w 4-kołowym napędzie różnicowym (`FL`, `FR`, `RL`, `RR`) na podstawie:
- odczytów 3 pozostałych sprawnych enkoderów (`FL`, `FR`, `RL`),
- zadanych komend sterujących (`cmd_linear_mps`, `cmd_angular_rps`, `target_w_rr`),
- wyjść regulatorów PID ze sprawnych kół (`pid_u_fl`, `pid_u_fr`, `pid_u_rl`).

## Struktura paczki
- `src/fallback_estimator/`
  - `types.py`: konfiguracja łazika (`RoverConfig`), profile jazdy (`DriveProfile`), typy awarii (`EncoderFaultType`) i rekord telemetrii (`WheelTelemetryStep`).
  - `pid.py`: dyskretny regulator PID z nasyceniem i anti-windup (`WheelPIDController`) oraz kwantyzacja bitowa kąta `0-360` stopni z bezpiecznym różniczkowaniem przez zero.
  - `synthetic.py`: generator fizyczny z 5 profilami jazdy (`straight_accel`, `sine_slalom`, `pivot_turn`, `stop_and_go`, `reverse_maneuver`), asymetrią osi i poślizgiem w zakręcie, awariami enkoderów (`STUCK_ZERO`, `FROZEN`, `DROPOUT`, `BIAS`) oraz symulacją zamkniętej pętli PID.
  - `dataset.py`: eksport i odczyt CSV przez Pandas, 3 zestawy cech (`F1_encoders_only`, `F2_encoders_cmd`, `F3_full_control`), blokada przecieku danych (`validate_feature_cols`), normalizacja na zbiorze treningowym (`FeatureNormalizer`) i datasety PyTorch (`StepDataset`, `SequenceDataset`).
  - `models.py`: modele PyTorch (`SingleStepMLP`, `WindowMLP`, `RecurrentGRU`).
  - `train.py`: pętla treningowa na GPU/CPU z early stopping i benchmarkiem modeli oraz zestawów cech (`run_benchmark`).
  - `onnx_export.py`: wrapper normalizujący (`NormalizedEstimatorWrapper`), eksport do pliku ONNX (`export_to_onnx`) i weryfikacja zgodności z `onnxruntime`.
- `tests/`: testy jednostkowe (`test_pid.py`, `test_synthetic.py`, `test_dataset.py`, `test_models_and_onnx.py`).

## Wyniki benchmarku (RTX 3060)
Zbiór syntetyczny: 80 epizodów treningowych, 15 walidacyjnych i 15 testowych (po 12 s przy 50 Hz, okno `K = 16` kroków = 0.32 s). Zwycięski model wybrany na zbiorze walidacyjnym to `RecurrentGRU` na zestawie `F2_encoders_cmd` (3 777 parametrów, wyeksportowany do ONNX i zweryfikowany w `onnxruntime`).

| Model | Zestaw cech | Parametry | `test_rmse` [rad/s] | `test_mae` [rad/s] | `test_max_error` [rad/s] |
|---|---|---:|---:|---:|---:|
| `RecurrentGRU` | `F2_encoders_cmd` | 3 777 | 0.0622 | 0.0487 | 0.2966 |
| `RecurrentGRU` | `F3_full_control` | 4 161 | 0.0624 | 0.0493 | 0.2640 |
| `WindowMLP` | `F3_full_control` | 11 393 | 0.0632 | 0.0498 | 0.3606 |
| `WindowMLP` | `F2_encoders_cmd` | 7 297 | 0.0671 | 0.0523 | 0.4178 |
| `RecurrentGRU` | `F1_encoders_only` | 3 585 | 0.0707 | 0.0557 | 0.3450 |
| `WindowMLP` | `F1_encoders_only` | 5 249 | 0.0712 | 0.0559 | 0.3579 |
| `SingleStepMLP` | `F3_full_control` | 2 753 | 0.0898 | 0.0712 | 0.3485 |
| `SingleStepMLP` | `F2_encoders_cmd` | 2 497 | 0.0971 | 0.0760 | 0.4154 |
| `SingleStepMLP` | `F1_encoders_only` | 2 369 | 0.1395 | 0.1105 | 0.5691 |
| `Baseline_Copy_FR_to_RR` | `FR_only` | 0 | 0.1400 | 0.1110 | 0.5772 |

## Kolejne etapy
- Wykresy w `matplotlib` (kwantyzacja bitowa 8-bit vs 12-bit, rekonstrukcja prędkości i kąta 0-360 stopni, zamknięta pętla PID po awarii `STUCK_ZERO`, porównanie modeli i cech).
- Skrypt uruchomieniowy generujący dane, trening, ONNX i wykresy jednym poleceniem.

## Uruchomienie lokalne (`uv`)

Środowisko jest skonfigurowane pod Pythona 3.12 oraz PyTorch z CUDA (`cu128`).

```powershell
uv sync
uv run ruff check .
uv run pytest -v
```
