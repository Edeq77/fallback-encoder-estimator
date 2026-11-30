# Fallback Encoder Estimator (KNR PW — Rekrutacja 26Z)

Projekt rekrutacyjny w **Dziale Autonomii** sekcji **KNR Rover Team** (Koło Naukowe Robotyków Politechniki Warszawskiej).

## Cel projektu
Estymacja prędkości obrotowej i przyrostu kąta uszkodzonego enkodera prawego tylnego koła (`RR`) w 4-kołowym napędzie różnicowym (*skid-steer*, 4 napędzane koła `FL`, `FR`, `RL`, `RR`) na podstawie:
- odczytów 3 pozostałych sprawnych enkoderów (`FL`, `FR`, `RL`),
- zadanych komend sterujących (`cmd_linear_mps`, `cmd_angular_rps`, `target_w_rr`),
- wyjść regulatorów PID ze sprawnych kół (`pid_u_fl`, `pid_u_fr`, `pid_u_rl`).

## Struktura paczki
- `src/fallback_estimator/`
  - `types.py` — konfiguracja łazika (`RoverConfig`), profile jazdy (`DriveProfile`), typy awarii (`EncoderFaultType`) oraz rekord telemetrii (`WheelTelemetryStep`).
  - `pid.py` — dyskretny regulator PID z nasyceniem i *anti-windup* (`WheelPIDController`) oraz kwantyzacja bitowa kąta `0–360°` z bezpiecznym różniczkowaniem przez zero (`quantize_angle_deg`, `angle_diff_deg`, `angle_diff_radps`).
  - `synthetic.py` — wieloepizodowy generator fizyczny z 5 profilami jazdy (`straight_accel`, `sine_slalom`, `pivot_turn`, `stop_and_go`, `reverse_maneuver`), asymetrią osi i poślizgiem w zakręcie, awariami enkoderów (`STUCK_ZERO`, `FROZEN`, `DROPOUT`, `BIAS`) oraz symulacją zamkniętej pętli PID (`simulate_closed_loop_fault`).
  - `dataset.py` — eksport/odczyt CSV przez **Pandas**, 3 zestawy cech (`F1_encoders_only`, `F2_encoders_cmd`, `F3_full_control`), blokada przecieku danych (`validate_feature_cols`), normalizacja na zbiorze treningowym (`FeatureNormalizer`) oraz datasety PyTorch (`StepDataset`, `SequenceDataset`).
- `tests/` — testy jednostkowe (`test_pid.py`, `test_synthetic.py`, `test_dataset.py`).

## Kolejne etapy
- Modele PyTorch (`SingleStepMLP`, `WindowMLP`, `RecurrentGRU`) i benchmark zestawów cech `F1–F3`.
- Eksport najlepszego modelu do **ONNX** (`onnxruntime` parity check).
- Wizualizacja wyników (`matplotlib`) i demonstracja zamkniętej pętli PID po awarii enkodera.

## Uruchomienie lokalne (`uv`)

Środowisko jest skonfigurowane pod Pythona 3.12 oraz PyTorch z CUDA (`cu128` dla GPU NVIDIA na Windows/Linux).

```powershell
uv sync
uv run ruff check .
uv run pytest -v
```
