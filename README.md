# Fallback Encoder Estimator

Estymacja prędkości obrotowej i przyrostu kąta uszkodzonego enkodera prawego tylnego koła (`RR`) w 4-kołowym napędzie różnicowym (`FL`, `FR`, `RL`, `RR`).

## Dane wejściowe

- odczyty 3 pozostałych sprawnych enkoderów (`FL`, `FR`, `RL`),
- zadane komendy sterujące (`cmd_linear_mps`, `cmd_angular_rps`, `target_w_rr`),
- wyjścia regulatorów PID ze sprawnych kół (`pid_u_fl`, `pid_u_fr`, `pid_u_rl`).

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

Zbiór syntetyczny: 80 epizodów treningowych, 15 walidacyjnych i 15 testowych (po 12 s przy 50 Hz, okno `K = 16` kroków = 0.32 s). Model `RecurrentGRU` na zestawie `F2_encoders_cmd` (3 777 parametrów) uzyskał najniższy błąd na zbiorze walidacyjnym i został wyeksportowany do ONNX (zgodność z `onnxruntime`: `max_abs_diff = 7.15e-07`).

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

## Wykresy

Skrypt `scripts/run_pipeline.py` generuje świeże wykresy PNG (`300 DPI`) w katalogu `outputs/plots/`. Zapisane wyniki poglądowe znajdują się w `assets/plots/`:

### 1. Kwantyzacja bitowa i szum

Porównanie rozdzielczości 8 bitów i 12 bitów oraz wpływu szumu pomiarowego na kąt 0-360 stopni i wyznaczaną z niego prędkość obrotową.

![Wpływ rozdzielczości bitowej enkodera na pomiar kąta i prędkości](assets/plots/01_quantization_and_noise.png)

### 2. Estymacja prędkości i kąta po awarii enkodera RR

Przebieg 4 kół w slalomie, awaria `STUCK_ZERO` od `t = 4.0 s`, odtworzenie prędkości przez `RecurrentGRU` oraz całkowanie kąta 0-360 stopni na tle kopiowania `FR -> RR`.

![Przebieg 4 kół i estymacja prędkości uszkodzonego enkodera RR](assets/plots/02_wheel_estimation_comparison.png)

### 3. Zamknięta pętla PID po awarii STUCK_ZERO

Zachowanie regulatora PID w pętli zamkniętej: ślepy PID wpada w nasycenie `+1.0`, natomiast PID wsparty estymatorem utrzymuje zadaną trajektorię koła `RR`.

![Zamknięta pętla PID po awarii STUCK_ZERO](assets/plots/03_closed_loop_pid_recovery.png)

### 4. Benchmark architektur, zestawów cech i krzywe uczenia

Zestawienie `test_rmse` dla wszystkich architektur i zestawów cech na tle linii bazowej `FR -> RR` oraz krzywe uczenia z punktem early stopping.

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
