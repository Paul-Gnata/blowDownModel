import numpy as np
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

def gridMinor(ax=None):
    """Add minor grid to current plot."""
    
    if ax is not None:
        ax.grid(which='major', color='#DDDDDD', linewidth=0.8)
        ax.grid(which='minor', color='#EEEEEE', linestyle=':', linewidth=0.5)
        ax.minorticks_on()
    else:
        plt.grid(which='major', color='#DDDDDD', linewidth=0.8)
        plt.grid(which='minor', color='#EEEEEE', linestyle=':', linewidth=0.5)
        plt.minorticks_on()
    
def defaultPalatinoInterpreter():
    # Changing plot default settings
    plt.rcParams["font.family"] = 'Palatino' # 'Palatino Linotype'
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["font.size"] = 18
    plt.rc('lines', linewidth = 1.5)
    plt.rc('axes', axisbelow=True)
    
def hLaw(mfr, mfr0, coeffs):
    h0, alpha, hNat = coeffs
    
    # Fallback
    if np.abs(mfr) < 1e-6:
        return hNat
    
    return max(h0 * (np.abs(mfr) / mfr0) ** alpha, hNat)
    
# Blow-down system of equation, with known mass flow rate
def blowDownSystem(data, fluid, settings):

    # Extract ODE options
    method  = settings['ivpSolver']
    absTol  = settings['absTol']
    relTol  = settings['relTol']
    maxStep = settings['maxStep']
    
    # Extract pressure threshold for latching
    pThresh = settings['pThresh']

    # Extract geometry
    ri   = settings['ri']         # [m]      Tank internal radius
    V    = settings['Vt']         # [m3]     Tank internal volume
    Awi  = settings['Awi']        # [m2]     Internal wetted area
    Awe  = settings['Awe']        # [m2]     External wetted area
    cfs  = settings['coeffs']     # []
    he   = settings['heCoeff']    # [W/m2/K] External convection coefficient 
    Tenv = settings['Tenv']       # [K]      Source temperature for external convection
    nTk  = settings['nTanks']     # [-]      Number of GTs in parallel
    
    # Wall layer properties — each dict: 't' [m], 'lam' [W/mK], 'rho' [kg/m3], 'cp' [J/kgK]
    wallCF = settings['wallCF']
    wallAd = settings['wallAd']
    wallTi = settings['wallTi']
    
    # Interface radii [m]
    r1 = ri + wallTi['t']    # Ti outer  / Ad inner
    r2 = r1 + wallAd['t']    # Ad outer  / CF inner  
    r3 = r2 + wallCF['t']    # CF outer
        
    # Compute equivalent length from wetted area
    L = Awi / (2 * np.pi * ri)
    
    # Compute log-mean radii for centred nodes
    rlmTi = (r1 - ri) / np.log(r1 / ri)
    rlmAd = (r2 - r1) / np.log(r2 / r1)
    rlmCF = (r3 - r2) / np.log(r3 / r2)

    # Compute convective resistance
    rConvE = 1.0 / (he * Awe)
    rConvI = lambda mfr, mfr0: 1.0 / (hLaw(mfr, mfr0, cfs) * Awi)
    
    # Compute inter-node resistances [K/W] — half layers with log-mean radii
    rExt2CF = rConvE + np.log(r3 / rlmCF) / (2 * np.pi * wallCF['lam'] * L)                     # outer convection → CF node
    rCF2Ad  = np.log(rlmCF / r2) / (2 * np.pi * wallCF['lam'] * L) \
            + np.log(r2 / rlmAd) / (2 * np.pi * wallAd['lam'] * L)                              # CF node  → Ad node
    rAd2Ti  = np.log(rlmAd / r1) / (2 * np.pi * wallAd['lam'] * L) \
            + np.log(r1 / rlmTi) / (2 * np.pi * wallTi['lam'] * L)                              # Ad node  → Ti node
    rTi2Gas = lambda mfr, mfr0: np.log(rlmTi / ri) / (2 * np.pi * wallTi['lam'] * L) \
                                + rConvI(mfr, mfr0)                                             # Ti node  → gas

    # Compute thermal mass of each layer per tank [J/K]
    cTi = wallTi['rho'] * wallTi['cp'] * np.pi * (r1**2 - ri**2) * L
    cAd = wallAd['rho'] * wallAd['cp'] * np.pi * (r2**2 - r1**2) * L
    cCF = wallCF['rho'] * wallCF['cp'] * np.pi * (r3**2 - r2**2) * L
    
    # Activation profile and external wall temperature
    tSpan      = data['t'].astype(float)
    activation = data['activation'].astype(float)

    # Retrieve mass flow fit (supplier, characterised at T_ref)
    mfrSpan = data['mfr']

    # Retrieve gas constant
    rGas = PropsSI('GAS_CONSTANT', fluid) / PropsSI('MOLAR_MASS', fluid)

    # Initial conditions
    T0   = settings['T0']  
    m0   = PropsSI('Dmass', 'T', settings['Tload'], 'P', settings['pLoad'], fluid) * V
    
    # Initial mass flow
    mfr0 = np.polyval(mfrSpan, PropsSI('P', 'T', T0, 'Dmass', m0/V, fluid)) / nTk

    # Assemble initial conditions
    init = np.array([m0, T0, T0, T0, T0])
    
    # Define event function
    def depletionEvent(t, state):
        event = state[0] - settings['minResidualMass']
        return event
    depletionEvent.direction  = -1
    depletionEvent.terminal = True
    
    # Initialize latch
    latch = [True]

    # ODE system
    def sysODE(t, state):
        m, Tg, Tcf, Tad, Tti = state

        # Pressure from state via real gas EOS
        rho = m / V
        p   = PropsSI('P', 'T', Tg, 'Dmass', rho, fluid)
                
        # One-way latch: once p drops below threshold, stays closed forever
        if p < min(pThresh):
            latch[0] = False
            
        # Mass flow: MOOG fit * activation * temperature correction
        act = np.interp(t, tSpan, activation) * float(latch[0])
        
        # Correct mfr accounting for nTanks in parallel
        mfr = np.polyval(mfrSpan, p) * act / nTk * np.sqrt(Tenv/Tg)

        # Compute heat fluxes [W] — positive = inward
        qExt2CF = (Tenv - Tcf) / rExt2CF
        qCF2Ad  = (Tcf  - Tad) / rCF2Ad
        qAd2Ti  = (Tad  - Tti) / rAd2Ti
        qTi2Gas = (Tti  - Tg) / rTi2Gas(mfr, mfr0)

        # Thermodynamic properties at current state
        cv = PropsSI('Cvmass', 'T', Tg, 'P', p, fluid)

        # Draw the system of ODEs
        dm   = -mfr
        dTg  = (qTi2Gas - mfr * rGas * Tg) / (m * cv)
        dTcf = (qExt2CF - qCF2Ad) / cCF
        dTad = (qCF2Ad  - qAd2Ti) / cAd
        dTti = (qAd2Ti  - qTi2Gas) / cTi
        
        return [dm, dTg, dTcf, dTad, dTti]

    # Solve the ODE system
    sol = solve_ivp(sysODE, (tSpan[0], tSpan[-1]), init, t_eval=tSpan, method=method, atol=absTol, rtol=relTol, max_step=maxStep, events=depletionEvent)
    
    # Include also pressure
    pEvol = PropsSI('P', 'T', sol.y[1], 'Dmass', sol.y[0]/V, fluid)

    return [pEvol , sol.y]

def optimizeHeatCoefficient(data, fluid, settings):
    
    # Reference temperature measurement
    Tmeas = data['TTank']

    iteration = [0]

    def costFcn(coeffs):
        iteration[0] += 1
        if coeffs[0] <= 0 or coeffs[2] <= 0:
            return 1e10
                
        settings['coeffs'] = coeffs
        
        try:
            sol = blowDownSystem(data, fluid, settings)
            Tsim = sol[1][1]
            
            if len(Tsim) < len(Tmeas):
                return 1e10
        except Exception:
            return 1e10
        
        err = np.sum((Tsim - Tmeas) ** 2)
        
        # Print progress
        print(f"Iter {iteration[0]:4d} | h0={coeffs[0]:7.2f}  alpha={coeffs[1]:6.3f}  h_nat={coeffs[2]:5.2f} | cost={err:.4f} K2")
        
        return err

    # Initial guess: h0, alpha, h_nat
    x0     = np.array([15.0, -0.1, 5.0])
    bounds = [(1.0, 150.0), (-2.0, 2.0), (1.0, 20.0)]

    result = minimize(costFcn, x0, method='Nelder-Mead', bounds=bounds,
                      options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 500, 'disp': True})

    return result
        
    