# Design comparison (N = 5000 Monte Carlo builds, seed 42)

BW spec: >= 10 MHz. Yield target: >= 95 %.

| Cf [pF] | LTspice -3 dB [MHz] | Simple model BW [MHz] | Simple model yield | SPICE-calibrated BW [MHz] | SPICE-calibrated yield |
| --- | --- | --- | --- | --- | --- |
| 1.5 | 12.57 | 10.61 | 92.3 % (387 BW fails) | 12.68 | 100.0 % (0 BW fails) |
| 1.4 | 13.90 | 11.37 | 100.0 % (0 BW fails) | 13.78 | 100.0 % (0 BW fails) |

The simple model (1/(2*pi*Rf*Cf)) is conservative by about 20 % against LTspice. The calibrated model is an empirical fit to the two LTspice points (error about 1 %).
