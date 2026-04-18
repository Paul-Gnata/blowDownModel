import numpy as np
import matplotlib.pyplot as plt
from usefulFunctions import defaultPalatinoInterpreter, gridMinor, blowDownSystem

# Load the interpreter
defaultPalatinoInterpreter()

# %% SETTINGS

# Generate an allocation library
data = {}
settings = {}

# ODE options
settings['ivpSolver'] = 'BDF'
settings['absTol']    = 1e-6
settings['relTol']    = 1e-3
settings['maxStep']   = 2.5e-2

# Geometry and thermal properties
settings['hiCoeff'] = 15
settings['heCoeff'] = 15
settings['Tenv']    = 293
settings['coeffs']  = [15, -0.65, 22]

"""
settings['Awi']     = 1.121
settings['Awe']     = 1.166
settings['nTanks']  = 2
settings['Vt']      = 87.5e-3
settings['ri']      = 216.5e-3

"""

settings['Awi']    = 0.682
settings['Awe']    = 0.700
settings['nTanks'] = 1
settings['Vt']     = 50e-3
settings['ri']     = 207.5e-3

# Set minimum residual mass for ODE termination
settings['minResidualMass'] = 0.5

# Initial conditions
settings['T0']    = 293

"""
settings['Tload'] = 333
settings['pLoad'] = 328e5
"""

settings['Tload'] = 290
settings['pLoad'] = 308e5


# Pressure latch threshold
settings['pThresh'] = [9.5e5 , 12e5]

# Gas tank thermodyn properties
settings['wallCF'] = {'t': 8.4e-3,   'lam': 7.0,  'cp': 700.0,  'rho': 1600.0}
settings['wallAd'] = {'t': 0.25e-3,  'lam': 0.20, 'cp': 1200.0, 'rho': 1300.0}
settings['wallTi'] = {'t': 0.813e-3, 'lam': 12.0, 'cp': 350.0,  'rho': 4430.0}


# %% ACTIVATION

# Build an activation profile
tWdw = 300.0
dt   = 1e-3
tOn  = 950e-3
tOff = 50e-3
per  = tOn + tOff

# Assemble the span
tSpan      = np.arange(0.0, tWdw, dt)
tMod       = np.mod(tSpan, per)
activation = (tMod < tOn).astype(float) - np.linspace(0.06, 0, len(tSpan))*(tMod < tOn)

# Save in data dict
data['t']          = tSpan
data['activation'] = activation

# Digitized raw mfr data
mfrData     = np.array([[3051.99 , 3888.9 , 4529.91], [0.86778 , 1.1063 , 1.2845]])
mfrData[0] *= 0.069*1e5
mfrData[1] *= 0.453592

# Compute mSpan from linear fitting
data['mfr'] = np.polyfit(mfrData[0], mfrData[1], 1)

# Solve system of ODEs
[p, y] = blowDownSystem(data, 'N2', settings)


# %% PLOT DATA

plt.close('all')

# Pressure
fig, ax1 = plt.subplots()
ax2 = ax1.twinx()

ax1.plot(tSpan, p*1e-5, color='C0')
ax2.plot(tSpan, y[1]-273, color='C1')

ax1.set_xlabel('Time, $s$')
ax1.set_ylabel('Pressure, $barG$', color='C0')
ax1.tick_params(axis='y', colors='C0')
ax2.set_ylabel('Temperature, $°C$', color='C1')
ax2.tick_params(axis='y', colors='C1')

gridMinor(ax1)
