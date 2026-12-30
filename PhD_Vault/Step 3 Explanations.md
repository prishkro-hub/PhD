### 1. Exact Non-Hermitian LZ (Akulin & Schleich) vs. Overdamped FGR Lorentzian Integral (Step 3)

Both Akulin & Schleich (1992) and the overdamped Fermi Golden Rule (FGR) limit in Step 3 solve the two-level crossing problem with irreversible decay out of the excited state $|2\rangle$, and both yield the exact same decay-rate-independent survival probability for an infinite linear sweep 1-3:

$$P_{\text{surv}}(R) = |c_1(+\infty)|^2 = \exp\!\left(-\frac{2\pi\,(V_{\text{off}}(R)/\hbar)^2}{v_{\text{rel}}}\right) = e^{-\alpha(R)}$$

Their mathematical mechanisms and regimes of validity compare as follows:

- Akulin & Schleich (exact, all $\Gamma_1^S$):
    
- Setup & method: They consider a linear detuning sweep ($\delta \propto t$) with constant coupling $V$ and irreversible decay of the upper level to a continuum (corresponding to $|2\rangle = |g_\tau, e_S\rangle \to |g_\tau, g_S\rangle$ at rate $\Gamma_1^S$) 2, 4, 5. Solving the coupled non-Hermitian Schrödinger equations via the Laplace contour-integral method (which is equivalent to analytical continuation of the non-decaying LZ solution via $t \to t + i\gamma/\alpha_{\text{slope}}$) and evaluating the $t \to +\infty$ limit by stationary phase leaves two saddle points: one whose contribution vanishes at large $t$, and one near the origin that reduces to a $\Gamma$-function representation 1, 6-8.
    
- Result: The resulting lower-state survival probability $P_{11} = \exp(-2\pi V^2 / \text{slope})$ is strictly independent of the decay rate for any coupling-to-decay ratio, reproducing the standard non-decaying LZ formula 1, 2, 9. (By contrast, if the upper level relaxes longitudinally back to $|1\rangle$ rather than leaving the two-state subspace, the dynamics require Bloch equations and the photon yield depends on the quenching parameter 4, 9-11.)
    
- Overdamped / FGR Lorentzian integral (Step 3, large $\Gamma_1^S$):
    
- Setup & method: In the overdamped regime $\Gamma_1^S \gg V_{\text{off}}/\hbar$, adiabatic elimination of $c_2$ (setting $\dot{c}_2 \approx 0$) reduces the non-Hermitian dynamics to a single instantaneous decay rate for $|1\rangle$ 3, 12:
    
- $$\Gamma_{\text{pair}}(t) = \frac{2\,(V_{\text{off}}/\hbar)^2\,\Gamma_2^S}{(v_{\text{rel}} t)^2 + (\Gamma_2^S)^2}, \qquad \Gamma_2^S = \frac{\Gamma_1^S}{2}$$
    
- Connection to Vitanov & Stenholm's general adiabatic formula: This is the linear-detuning, constant-coupling specialization of Vitanov & Stenholm's general large-decay formula (their Eq. 19, where their $\Gamma$ equals $\Gamma_2^S = \Gamma_1^S/2$):
    
- $$P_1(\infty) \approx \exp\!\left(-\int_{-\infty}^{\infty} \frac{\Gamma V^2(t)}{\Delta^2(t) + \Gamma^2}\,dt\right) \qquad (\Gamma^2 + \Delta^2 \gg V^2)$$ 12, 13.
    
- Why $\Gamma_1^S$ cancels: Integrating the Lorentzian over $(-\infty, \infty)$ gives $\frac{2(V_{\text{off}}/\hbar)^2 \Gamma_2^S}{v_{\text{rel}}} \cdot \frac{\pi}{\Gamma_2^S} = \alpha(R)$, because the area under a Lorentzian is independent of its width $\Gamma_2^S$ 3.
    

### 2. Exact Conditions Under Which Vitanov & Stenholm Say Finite Sweep Duration (and Non-Ideal Models) Break $\Gamma_1^S$-Independence

Vitanov & Stenholm (1997) explicitly conclude that independence of the ground-state survival probability from the decay rate holds only for the original infinite, constant-coupling, linear-detuning Landau–Zener model 14. In their finite Landau–Zener model (coupling active over a finite duration, parameterized by dimensionless sweep duration $\tau$, dimensionless decay rate $\gamma = \Gamma/\beta$, and coupling parameter $\alpha = V/(2\beta)$) 15-17, the large-$\gamma$ adiabatic-elimination result (Eq. 20) is:

$$P_1 \approx \exp\!\left(-4\alpha^2 \arctan\!\left(\frac{\tau}{\gamma}\right)\right)$$ 17.

This recovers the $\Gamma$-independent LZ formula $e^{-2\pi\alpha^2}$ only in the limit $\tau \to \infty$ (specifically $\tau \gg \gamma$, so $\arctan(\tau/\gamma) \to \pi/2$) 16, 17. Finite sweep duration breaks $\Gamma_1^S$-independence under two distinct conditions:

1. Overdamped / large-decay breakdown ($\gamma \gtrsim \tau$, i.e., $\hbar\Gamma_2^S \gtrsim \Delta_{\text{rel,half}}$):
    
2. When the decay rate becomes comparable to or exceeds the finite sweep span, $\arctan(\tau/\gamma)$ drops below $\pi/2$ and scales as $\tau/\gamma$ 15, 17. As a result, $P_1 \to 1$ as $\gamma$ increases—a phenomenon Vitanov & Stenholm call quantum overdamping 14, 15. This is the exact validity bound used in Step 3 ($\Delta_{\text{rel,half}} \gg \hbar\Gamma_2^S(E)$), which holds across the main outer excursion on Al-Sapp and breaks down near $E \gtrsim 10 E_0$ 18.
    
3. Small-decay / finite-duration coherent deviation ($\gamma \lesssim 1$ when $\tau$ is not asymptotically large):
    
4. As shown in Vitanov & Stenholm's exact numerical curves (Fig. 2, e.g., for $\alpha=2, \tau=1$ and $\alpha=1, \tau=4$), when $\tau$ is finite and $\gamma$ is small ($\gamma \lesssim 1$), the exact survival probability rises above the large-$\gamma$ asymptotic curve and varies with $\gamma$ rather than remaining flat at $e^{-2\pi\alpha^2}$ 15. Only when $\tau$ is sufficiently large (e.g., $\tau = 16$ in Fig. 2) does the small-$\gamma$ plateau flatten onto the $\Gamma$-independent LZ value before turning upward at $\gamma \gtrsim \tau$ 15.
    

Additional non-LZ conditions where $\Gamma$-independence breaks down (Vitanov & Stenholm Secs. IV–VI):

- Time-dependent / pulsed coupling $V(t)$: Both in the Demkov–Kunike model ($V(t) = A\operatorname{sech}(t/T)$, $\Delta(t) = B\tanh(t/T) + D$) and in a modified LZ model with linear detuning but non-constant $V(t)$, $P_1$ retains an explicit $\Gamma$-dependence 16, 19, 20.
    
- Nonlinear detuning $\Delta(t) \propto t^n$ ($n > 1$): Even for infinite duration and constant coupling, $P_1$ depends on $\Gamma$ as $\exp\!\left(-\text{const}\cdot \Gamma^{-1 + 1/n}\right)$, with the $\Gamma$-dependence growing stronger as $n$ increases 12, 17.
    
- Constant detuning $\Delta(t) = \text{const}$: $P_1(\Gamma)$ is non-monotonic and exhibits a minimum (maximum population loss) at $\Gamma \approx \Delta$ 14, 21.
    

📊 Would you like to check how the small-$\gamma$ finite-duration condition ($\tau$ vs. $1$ and $\alpha$) maps onto the Al-Sapp sweep parameters in Swept_Bath_Tau_S_Cross_Relaxation_Derivation.md?