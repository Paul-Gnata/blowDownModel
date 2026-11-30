# blowDownModel

Transient model of a high-pressure gas tank (N₂) emptying in blow-down mode through a pulsed valve, with wall heat transfer through a composite tank wall.

It predicts how tank **pressure and gas temperature** evolve during a firing sequence: when the pressure drops below the regulator/latch threshold, how much the gas cools, and how much the wall heats it back.

## Model

- **Gas:** real-gas properties of N₂ from CoolProp; initial mass computed from the loading pressure and temperature.
- **Mass flow:** linear fit of the supplier's flow-vs-pressure data, scaled by an on/off activation profile (pulsed duty cycle).
- **Wall:** a three-layer composite overwrapped vessel (titanium liner, adhesive, carbon fibre), modelled as a lumped thermal network with log-mean radii. Each layer is a node with its own thermal mass.
- **Heat transfer:**
  - Inside: a convection coefficient that depends on mass flow, `h = max(h0·(ṁ/ṁ0)^α, h_nat)`.
  - Outside: natural convection to ambient.
- **Solver:** `scipy.integrate.solve_ivp` (BDF) on the state `[gas mass, gas T, Ti T, adhesive T, CF T]`, with a depletion event at the minimum residual mass and pressure-latch logic.
- **Calibration:** `optimizeHeatCoefficient` fits the heat-transfer coefficients (`h0`, `α`, `h_nat`) to a measured tank temperature trace with `scipy.optimize.minimize`.

## Usage

```bash
pip install numpy scipy matplotlib pandas CoolProp
python mainSimulator.py
```

All inputs (tank geometry, wall layers, loading conditions, latch thresholds, activation profile) are set at the top of `mainSimulator.py`. The output is a plot of pressure and gas temperature over time.

## Files

- `mainSimulator.py`: settings, activation profile, run and plots
- `usefulFunctions.py`: ODE system (`blowDownSystem`), heat-transfer law, coefficient calibration, plot helpers

Author: Paolo Gnata
