# What can MRI phase reveal about sleep?

**Kevin T.N**<br>
Epistemologist, Viet Nam

Separating EEG prediction, image reconstruction and physical source identification

### Abstract

A slow electrical wave recorded at the scalp can coincide with a change in the angle of a magnetic resonance signal. How much does that coincidence tell us about the current that generated the wave? This study follows the question from the measurement of a single slice to predictions in people whose target phase had been withheld. It uses public, simultaneous electroencephalography (EEG) and complex magnetic resonance imaging (MRI) from one sleep study.

Across six participants tested over two nights, a reference phase map from the same person improved reconstruction of phase increments from concurrent image magnitude. Mean squared error fell by 17.75% and 12.30% in the two transfer directions relative to zero change. An earlier phase-level endpoint failed. A conservation model also admitted multiple explanations for a prescribed spatial pattern under explicit assumptions about return flow and gradient encoding.

In three further participants, a frozen motion model driven by EEG predicted the coefficient sign in all three but failed to outperform a constant coefficient. Concurrent magnitude reconstruction reduced voxel-level squared error by 27.21%. Adding the motion model appeared to reduce coefficient error by 65.31%. A constant offset achieved essentially the same reduction. The distinction between correcting mean bias and recovering individual differences is decisive for interpreting this result.

![Figure 1. Coefficients in the final three participants. The fixed motion rule assigns almost the same amplitude to three very different observations.](figures/coefficients.png)

> Scope. Secondary analysis of OpenNeuro ds005127. The tests concern local measurement operators and conditional models. The physiological origin of the association remains unresolved.

## 01 | The question behind the association

An EEG electrode and an MRI receiver observe different consequences of activity in the same body. Currents that contribute to a voltage at the scalp can also generate a magnetic field. A direct magnetic effect is therefore a reasonable hypothesis. The difficult step is inferring that route from the two readouts when other processes can affect both [1, 4].

### What the original analysis reports

Anthropic's Claude Conjecture 233 [1] compares measured phase with an EEG-derived prediction of a magnetic phase shift. The reported slope is a fraction of the predicted shift. Its development estimate was 0.56 in seven adults and its held-out estimate was 0.48 in three. After additional corrections, the estimate for all ten was 0.67 with standard error 0.15. A separate analysis across fifteen sleepers reported 0.59, falling to 0.01 with physiologically matched EEG replacement.

The original authors discuss movement, fluid flow and spatial ambiguity. In particular, a smooth alternative map left an estimated contribution of 0.10 with standard error 0.11 for the frontal source in one held-out analysis. The question here concerns the information needed to distinguish routes that share a measured projection.

| Quantity | What is compared | Meaning of one |
|---|---|---|
| Source slope [1] | Phase against predicted field effect | Predicted scale recovered |
| Correlation r | Standardized local contrasts | Perfect positive linear relation |
| Coefficient β | Phase increment on a unit RMS axis | One response unit per axis unit |
| Skill S | Squared loss against a baseline | Zero prediction error |

### How to read the argument

Sections 2–5 trace the measured signal through time and angle conventions. Sections 6–11 follow a mechanical alternative from an ideal model to a cross-night test. Sections 12–15 ask which constraints make that alternative feasible. Sections 16–20 seal predictions, compare them with new observations and separate their sources of improvement.

> A slope of 0.67 and a reduction in squared error of 27.21% cannot be subtracted. They have different numerators, denominators, response definitions and samples.

## 02 | From tissue to two instruments

### Biology gives the signals a shared context

EEG records differences in electrical potential. The orientation, timing and spatial arrangement of current sources affect what reaches a scalp electrode [4]. Averaging frontal electrodes emphasizes a common slow component but cannot determine a unique three-dimensional current distribution. During sleep, electrical, hemodynamic and cerebrospinal fluid fluctuations can be coupled [5]. Coupling makes these processes worth testing together. It does not supply a common delay or a velocity for a particular frontal voxel.

![Figure 2. Candidate paths from tissue to the recorded channels. Arrows express possible dependencies. The analysis observes the two endpoints and tests selected paths.](figures/routes.png)

### Chemistry determines what can contribute to an echo

Hydrogen nuclei in water-rich environments contribute to the received MRI signal. Molecular interactions affect longitudinal recovery and transverse coherence. Tissue composition, local magnetic susceptibility and exchange can affect frequency and phase [6, 7]. Experiments on tissue samples establish that exchange can contribute to frequency contrast [7]. They supply no estimate of a sleep-locked exchange effect in these recordings.

A voxel contains a weighted complex sum. If two components have equal amplitude and opposite small angles, their imaginary parts cancel while the magnitude changes only to second order. Changing the weights changes the angle of that same mixture. This is why a bright region in an anatomical image can guide a model without specifying the fraction of moving fluid in a functional image.

> The biological premise selects possible drivers. The chemistry motivates a mixture of signals. Only a measurement model connects either premise to a number in the experiment.

## 03 | How a field and a velocity enter phase

Represent a nonzero voxel by a complex number Z. Its length M is the magnitude, often displayed as brightness. Its direction is phase φ, defined modulo a full turn. In a simplified rotating frame, a local field offset contributes phase through its time integral. For constant offset during the echo time TE, the integral reduces to a product [6, 8].

$$ Z=M e^{i\phi},\qquad \phi_B=\gamma\int_0^{TE}\delta B_z(t)\,dt \simeq \gamma\,TE\,\delta B_z $$

A gradient G along the slice axis adds a field proportional to position. Substitute the constant-velocity approximation z(t) = z₀ + vt. The contribution splits into a position term and a velocity term. A balanced pair with zero net area removes the first in this idealization.

$$ \phi_G=\gamma(z_0 M_0+vM_1),\qquad M_k=\int t^kG(t)\,dt $$

### A unit check that matters for interpretation

Use γ = 2π × 42.58 million radians per second per tesla. For the illustrative pair of 2 ms lobes, amplitude 10 mT/m and center separation 8 ms, the absolute first moment is 1.6 × 10⁻⁷ T s²/m. At 1 mm/s this gives 0.0428 rad before mixture, spatial filtering and differencing. At TE = 36 ms the same single-component phase corresponds to an offset of about 4.44 nT. This is a conversion under an imposed waveform.

| Input | Role in the calculation | Status |
|---|---|---|
| 3 T, 36 ms echo, 3 s repetition | Acquisition context | Dataset protocol [2, 3] |
| First moment and orientation | Velocity to phase | Assumed in the scenario |
| Position and field stability | Linear expansion | Local approximation |
| Compartments and weights | Complex addition | Estimated proxies |

Phase-contrast MRI deliberately changes gradient moments to encode velocity [8]. Applying the equation to an ordinary functional acquisition requires its actual gradient history. Head motion can also change the field itself [9]. Neither a magnitude-derived displacement nor a nominal velocity limit determines that history.

## 04 | One volume contains many times

The input is OpenNeuro ds005127, release 2.0.3 [2]. Participants slept in one scanner under the acquisition procedures described by Moehlman and colleagues [3]. Each selected recording contains complex images, sleep staging and corrected EEG. The pilot used four people, later extended to six (A–F). G–L formed a new cross-night group. N–P formed the final three. The labels describe reuse within this study, irrespective of the participants used by [1].

### Step 1. Bind the electrical signal to the scanner clock

Average F3, F4 and Fz at 250 Hz. Filter the continuous trace in both directions with a fourth-order Butterworth bandpass from 0.5 to 2 Hz. This offline operation uses later EEG samples. Match volume triggers separated by 750 samples, then use the interleaved order to locate each slice. A representative time at the nominal echo is an approximation to an acquisition interval.

![Figure 3. One measured example from participant A, volume index 37. The points are sampled EEG values. The horizontal guide is elapsed time, with no interpolation of the waveform.](figures/clock.png)

The trigger is EEG sample 90,685. A single marker at 36 ms assigns −3.767 µV to the entire volume. The nominal times for slices 13 and 12 instead give +0.627 and +7.108 µV. Adjacent spatial indices can be 1.5 seconds apart. Treating all slices as simultaneous changes the predictor before any physiology is inferred.

### Step 2. Preserve the sampling boundary

Integrate the recorded fractions of each 30-second scoring epoch. Keep whole volumes in fully scored N2 or N3 sleep, allowing a boundary between two eligible epochs. Later transfer tests reserve the first 16 volumes for static information. For increments, require consecutiveness in original volume indices. Two retained samples separated by a waking interval never form a pair.

The timing audit follows earlier work by Zahorodnii [11]. An early local note incorrectly described slice duration as zero. The complex header gives approximately 60 ms but omits the slice axis. Companion magnitude images specify axis 3. The final analysis uses the documented interleaving convention. Trigger agreement leaves common acquisition delay unresolved.

## 05 | A change in coordinates can change a sign

### Step 3. Check what survives the choice of angle

Take two phase readings of +179° and −179°. Subtracting the written numbers gives −358°. On a circle the short positive change is +2°. Both descriptions refer to the same two complex observations. For a statistic that averages written differences, moving the cut where the scale wraps can change the fitted slope without changing a single measured sample.

![Figure 4. The same adjacent angles viewed on the circle and as written coordinates. At right, changing the branch cut in run E changes the sign of a local difference slope.](figures/circle.png)

In the six-run coordinate audit, the difference slope for E moved from +0.511 to −1.369 in units of 10⁻³ rad per design unit after a −1° change of cut. The level slope stayed negative in that comparison. A subsequent +1° test also reversed the level slope, from −0.758 to +0.437. The direction of the perturbation matters.

### Step 4. Define an increment with an explicit invariance

$$ U_t=Z_t/|Z_t|,\qquad d_t=\mathrm{Im}(U_{t+1}\overline{U_t})=\sin(\phi_{t+1}-\phi_t) $$

Multiplying both samples at one voxel by the same unit complex number cancels in the product. Adding complete turns to either written angle also leaves d unchanged. A changing reference can survive. The sine compresses large changes and identifies some different angles. Its stability against a coordinate convention therefore comes at a cost.

> This audit concerns the response operators implemented here. The public summary of [1] does not establish that its pipeline used the vulnerable subtraction. The sign change is evidence about our representation.

## 06 | What a timing control can rule out

### Step 5. Test the simplest geometric contrast

The pilot used right-minus-left anterior phase relative to a static reference, standardized within slice. In axial indices 12–37 the foreground threshold was 35% of the central reference magnitude's 95th percentile. Relative to the foreground median center, samples had to lie more than 0.12 grid half-lengths anterior and 0.08 half-widths lateral. This mask can include nonbrain tissue. Across A–D, the signed correlations with frontal EEG were +0.0123, +0.0113, −0.0212 and −0.0497. In D the circular estimate was −0.0298. In A the magnitude correlation was larger in absolute value than the phase correlation. A timing prediction developed on A and B failed its two held-out shift-tail criteria in C and D (0.1207 and 0.0968 against 0.05).

### Step 6. Construct two sources with identical observations

Consider opposite loadings at two locations. Let x be the standardized EEG trace, h a possible common disturbance, a and b signed loadings, u a phase scale and η measurement noise. Define the following observation model.

$$ Z_{\pm}=M_{\pm}\exp\{i[\,\pm u(ax+bh)+\eta_{\pm}\,]\} $$

When h = x and the remaining inputs are fixed, replacing (a, b) by (a + c, b − c) leaves both observations unchanged. Any deterministic statistic of those observations and x has the same value. The construction requires a disturbance with the same measured projection. A separate question is whether such a disturbance can arise in the scanner.

| Illustrative mechanism | Mean simulated slope | Joint passes / 300 |
|---|---:|---:|
| Direct, shared disturbance, or mixture¹ | 0.6690 | 283 each |
| Partially shared disturbance | 0.4007 | 267 |
| Independent disturbance | −0.0013 | 1 |
| Both terms off | −0.0010 | 1 |

¹ Three paired simulations used the same total loading of 0.67 by design. The gates required slope above 0.25, peak absolute slope at zero, absolute magnitude correlation below 0.10 and absolute swapped slope below 0.15. These are illustrative thresholds. Counts describe the chosen generator and cannot estimate an error rate for [1].

## 07 | Can motion imitate a shared signal?

### Step 7. Give the common disturbance a mechanism

Consider an ideal wire loop in a uniform static field B₀. Its normal initially points along x and rotates about y by angle θ. The magnetic flux is −B₀A sin θ for loop area A. Faraday induction produces a voltage proportional to angular speed. A point at horizontal coordinate x in the reference plane simultaneously moves along z. A balanced gradient pair can encode its speed into phase.

$$ V=B_0 A\cos\theta\,\dot\theta,\qquad v_z=-x\cos\theta\,\dot\theta,\qquad \phi_G\simeq\gamma M_1v_z $$

Set the direct neuronal term to zero. With 3 T, a loop area of 0.008 m², a sinusoidal 1 Hz rotation peaking at 0.5°/s and points at ±30 mm, the simulation gives 209.44 µV peak raw voltage and a signed phase contrast of −22.41 mrad at time zero. The maximum fractional magnitude loss in the uniform voxel calculation is only 3.63 × 10⁻⁸. Turning off the gradient pair removes its phase contribution. Turning off motion removes both signals. Real electrodes and tissue need not approximate this ideal loop.

### Step 8. Match physiology and leave amplitude free

Let s describe cardiac and respiratory phase. Suppose a disturbance w has a recurring mean and a variable part ε with conditional mean zero. Template correction may leave x = aε in EEG, while MRI measures y = bw.

$$ w=\mu(s)+\epsilon,\qquad \mathrm{Cov}(x,y)=ab\,\mathrm{E}[\mathrm{Var}(w\mid s)] $$

Replace x by an independent draw at exactly the same s. Under conditional independence its expected covariance with y is zero. A perfectly recurring artifact would behave differently. The swap is informative about recurrence, but variable amplitude can disappear under the same control. Finite swaps do not guarantee conditional independence.

The local clock audit checked both candidate physiological trigger channels. Only the analog stream matched the scanner markers. A linear alignment estimated on the first 40% of pulses left a maximum absolute discrepancy below 0.957 ms over the remaining 1,580 pairs. The clocks can agree this closely and still share an offset relative to the underlying biological event.

> A real-data challenge followed. Peripheral pulse and respiratory measurements were used to drive a fixed mechanical prediction. It scored below the baseline in all six A–F runs. The construction alone cannot explain the observations.

## 08 | Put the proposed motion inside anatomy

### Step 9. Build a spatial constraint before testing it

Rigidly register each T1- and T2-weighted structural volume to the mean magnitude of the first 16 functional volumes. Use six degrees of freedom, multiresolution mutual information and deliberate misalignments as checks. A rigid transform cannot correct spatially varying distortion. For D, the nearest available structural scan was from another session.

Fluid-rich regions can have a different balance of T1 and T2 contrast from surrounding tissue [6]. Normalize each image by a smoothed local reference. Subtract normalized T1 from normalized T2, map the interior 75th to 98th percentiles onto zero to one, clip and taper near the boundary. Call the resulting weight f. This choice imposes zeros that will matter in Section 14.

$$ Z=e^{i\phi_{\rm rot}}\left[(1-f)e^{i\gamma M_1 v_{\rm t}}+f e^{i\gamma M_1 v_{\rm f}}\right] $$

The mechanical scenario superposes closed four-edge loops in neighboring cells. Each loop contributes equal incoming and outgoing flux. Tissue and fluid velocities follow separate drivers derived from peripheral pulse and breathing. Unit-drive axial scales are 0.3 and 3 mm/s here. Later stress tests vary the permitted speeds. These are investigator choices. The weighted sum omits exchange dynamics, tissue elasticity and pressure-driven fluid mechanics.

### Step 10. Change what the model may learn

| Six people, A–F | Mean score | Information available |
|---|---:|---|
| Rigid mechanical scenario | −5.00% | Pulse and respiration |
| Added tissue and fluid loops | −4.92% | Also structural weights |
| Within-person calibration | 57.28% | Same run, blocked training |
| Separate spatial tiles | 56.38% | Opposite-tile magnitude |
| Training on five other people | −0.58% | Cross-person coefficients |

These scores use a local contrast and mean baseline. Four temporal blocks and a gap of more than ten volumes separated training from testing. The calibrated model included image motion, physiology, derivatives and local magnitude features. Its success raised a narrower question. Could a spatial map from a different night carry useful information?

## 09 | Derive a prediction from a static map

### Step 11. Linearize a small displacement

Imagine a fixed patch of tissue translated by a small displacement d in image coordinates. A stationary voxel samples the reference at its old coordinate minus d. To first order, fractional magnitude change follows the negative normalized magnitude gradient. A locally smooth phase field obeys a similar Taylor expansion.

$$ \frac{M_t-M_*}{M_*}\simeq-\frac{\nabla M_*}{M_*}\cdot d_t+c_t,\qquad \Delta\phi\simeq-\nabla\phi_*\cdot\Delta d $$

Each side of an anterior slice is divided into alternating 4 × 4 tiles. Estimate three displacement coefficients and an intercept by regularized least squares on one tile set. Use the coefficients to predict phase on the other. Reverse the roles to cover the region. The intercept absorbs a uniform change. The ridge penalty per sample is 0.001 on the three displacement coefficients and 10⁻⁹ on the intercept in the final operator.

![Figure 5. Spatial separation for one side of a slice. Magnitude samples determine a common displacement estimate. Held-out spatial tiles receive a prediction using their static phase gradients.](figures/tiles.png)

### Step 12. Keep the channels separate

The magnitude reference uses frames 1–16. The phase gradient averages neighboring signed angular increments of the complex mean of frames 1–8. Subtract a plane on each retained slice. For cross-night transfer, a rigid transform estimated from magnitude maps the donor gradient into target coordinates. A single signed gain learned on the donor scales the prediction.

Movement can change the field, local intensity can change without translation, and neighboring tiles can share reconstruction errors [9]. The inferred d is an apparent displacement. The target's concurrent magnitude is essential. This procedure reconstructs one channel from another during the same acquisition.

## 10 | A failed transfer changes the question

### Step 13. Keep the failed endpoint visible

In A–F, the average cross-night cosine between aligned phase-gradient maps was 0.9056 for matching people and 0.6663 for other donors. Each matching map ranked first within its row. Yet a gain trained on the donor night failed to transfer the phase level. Both directions produced negative average scores. A static resemblance need not predict dynamic changes.

![Figure 6. Same-person results in the exploratory six. The first row uses a centered level endpoint. The lower comparisons change the response. They are separate tests, not a progression in accuracy.](figures/endpoints.png)

### Step 14. Separate two meanings of change

Let a and b be the later and earlier angles relative to a common static reference. The difference of sine levels depends on the midpoint angle. The sine of the difference discards the common reference exactly.

$$ \sin a-\sin b=2\cos\!\left(\frac{a+b}{2}\right)\sin\!\left(\frac{a-b}{2}\right) $$

$$ \sin(a-b)=2\cos\!\left(\frac{a-b}{2}\right)\sin\!\left(\frac{a-b}{2}\right) $$

For the same small step, the first expression can reverse sign near a different midpoint. Replacing it with the second changes the scientific target. On the six already examined people the latter yielded positive scores in all twelve directions. This observation was exploratory. It determined the endpoint for the next group before their phase was inspected.

> In cross-night comparisons, “donor” denotes the source of the static map and gain. The destination still supplies its concurrent magnitude and reference geometry.

## 11 | Repeat the cross-night test in new people

### Step 15. Lock the target and the comparisons

Select G–L without reusing any of A–F. Freeze the sine of adjacent phase differences, through-origin gain, zero baseline, registration and the masks shared by all donors for a target. Require positive mean matched skill, superiority to wrong donors and wrong maps at fixed gain, both margins positive after each omission, and superiority to a ten-row circular shift. Each direction must pass separately.

| Mean skill in six people | Night 1 to 2 | Night 2 to 1 |
|---|---:|---:|
| Same map and gain donor as recipient | 17.75% | 12.30% |
| Wrong donor for both | 10.17% | 3.71% |
| Wrong map, correct gain | 10.05% | 3.24% |
| Correct map, wrong gain | 19.34% | 11.36% |
| Correct map, development group gain | 23.47% | 12.51% |
| Ten-row time shift | −11.90% | −18.33% |
| Reversed gain | −46.66% | −47.11% |

All six conditions passed in both directions. Swapping the map cost 7.70 and 9.06 percentage points. Swapping only the gain sometimes helped. The matching assignment ranked fifth and first among 720 possibilities. These ranks describe dependent comparisons on the same six people.

### The exception that limits the conclusion

Eleven of twelve matched scores were positive. For L, transferring from night 2 to night 1 scored −4.03%. Even choosing a gain with knowledge of that target gave a ceiling of about +0.045% for the same predictor. The spatial relationship itself was weak on that run. In the other direction a development-group gain raised skill from 10.96% to 40.93%.

The night 2 sleep table for L covered one fewer volume than the image header. This was recorded before scoring. Trimming boundary pairs and excluding L in a separate five-person analysis preserved the positive group comparison. The paired sample contains 3,655 adjacent pairs over 12 runs. Its two directions reuse people, maps and images.

> The repeatable feature is the usefulness of the spatial map. The origin of that map could include individual anatomy, positioning, field structure or acquisition effects.

## 12 | Which sources can give the same signal?

### Step 16. Test identifiability in a specified model

For one compartment, one measured axis and constant field and velocity over encoding, the dynamic phase is a linear combination. At fixed echo time and first moment, one equation contains two unknowns.

$$ \phi/\gamma=TE\,B_z+M_1v_z,\qquad B_{\rm eq}=(M_1/TE)\,v $$

A velocity-only world and a field-only world related by this conversion give the same complex signal when the remaining inputs are fixed. On a periodic domain let v be smooth, divergence-free and mean zero. The equivalent vector field is divergence-free. Define a mathematical current density by the magnetostatic curl equation.

$$ J_{\rm eq}=\frac{M_1}{\mu_0 TE}\,\nabla\times v $$

Divergence, curl and the prescribed mean fix the field on that domain. Numerical Fourier inversion on grids of side 13, 21 and 31 recovered the field to relative vector error below 1.47 × 10⁻¹⁵. This checks the constructed identity. A physical current must also be producible by tissue and compatible with the measured scalp voltage. No such joint construction follows from this calculation.

### Step 17. Break the imposed timing agreement

In an idealized velocity simulation, the same waveform drove flow and the EEG comparator. Eight internal qualitative checks could be satisfied. In a replay with recorded frontal EEG as both driver and comparator, the group peak occurred at zero. Advancing the driver by 200 ms moved the peak by 200 ms. Timing agreement was partly supplied by the design.

Driving the simulation with C3, C4 and Cz while retaining F3, F4 and Fz for scoring changed the result. All six runs had the wrong sign under the locked convention. Three peaked at zero and five met the swap rule. None passed all eight checks. Shared electrical references remain possible even across electrode groups.

> The equivalence proof, the multi-component simulation and the measured split-channel challenge use different assumptions. Only the first has exact observational equality by construction.

## 13 | What spatial filtering removes

### Step 18. State the conservation problem

Start with an idealized rectangular grid. Seal the external walls, top and bottom. Partition a horizontal section into compartments and permit lateral flow within each connected layer. Sum volume balance over all cells below a section. Internal faces cancel. In each compartment, the signed vertical flux across the section must sum to zero.

Let W contain a normalized indicator for each nonempty compartment. Forbid vertical return outside the observed cells for the moment. The observed vertical vector z must satisfy Wᵀz = 0. This is also sufficient for the unrestricted lateral problem. In a connected layer the incidence matrix spans exactly the vectors of zero sum. It can supply the lateral fluxes needed to balance the differences between consecutive sections.

### Step 19. Apply the same filter to both sides

Let Q be an orthonormal basis for the constant and two planar coordinates on a slice, and P the residual projection. A deplaned target t is observed. The raw vector that generated it is unknown.

$$ P=I-QQ^{\mathsf{T}},\qquad Pz=t\quad\Longleftrightarrow\quad z=t+Qc $$

$$ W^{\mathsf{T}}Qc=-W^{\mathsf{T}}t $$

A removed plane can carry flux even though it contributes nothing to the displayed residual. If U spans the null space of QᵀW with orthonormal columns, the relative residual floor is the length of the component in the forbidden subspace divided by the target length.

$$ \epsilon_{\min}=\frac{\|U^{\mathsf{T}}W^{\mathsf{T}}t\|_2}{\|t\|_2} $$

To see why, consider a vector in the range of P orthogonal to every feasible Pz. It must be orthogonal to every z with Wᵀz = 0, hence in the span of W. Orthogonality to Q restricts its coordinates to the span of U. The columns of WU therefore span the missing directions.

> This result is for the stated finite grid with lateral connectivity, equal face areas and no capacity bounds. It does not assume that slices acquired at different times are simultaneous measurements of a real flow field.

## 14 | The cost of an unseen return path

### Step 20. Allow flow outside the sampled region

For each participant construct a frontal point-source field shape using lateral, anterior and slice coordinates in metres. The local comparison field is proportional to the expression below. Remove the slice plane and normalize the retained map to unit root mean square. This geometry is explicit and simplified. It was never fitted to the source program of [1].

$$ F(x,y,z)=\frac{-x}{[x^2+(y-0.075)^2+(z-0.035)^2]^{3/2}} $$

In four sealed compartments, matching the deplaned target after filtering the candidate flow left a relative spatial error of 69.57–77.91% across A–F when vertical flow was forbidden outside the sampled region. With two compartments that error fell below 1.62 × 10⁻¹⁵. The plane had enough freedom to restore balance in those two-compartment grids.

![Figure 7. A section with net observed flux s. One hidden return carries the full burden. Distributing the same return lowers both the peak and the Euclidean norm. The diagram is schematic.](figures/return.png)

If n unobserved faces can carry total flux −s, Cauchy–Schwarz gives the smallest possible Euclidean norm. Equal sharing also minimizes the largest absolute face flux.

$$ \min\|q\|_2=|s|/\sqrt{n},\qquad \min\|q\|_\infty=|s|/n $$

Allowing return outside the sampled region permitted an exact match in every retained cell of the four-compartment construction. Concentrating return on one face per compartment and slice required exterior peaks 26.98–33.22 times the interior peak. Sharing across available faces reduced this ratio to 0.39–0.55. Lateral transport still costs flux. The calculation supplies no pressure, viscosity, anatomical conduit or proof of physiological feasibility.

## 15 | How far anatomy constrains the answer

### Step 21. Bound the error before imposing speed limits

Restrict nonzero fluid weight to cells with f > 0. Even unlimited speed cannot create a raw local contribution in a zero-weight cell under this assumption. Outside the support, the remaining freedom is the subtracted plane. Fit the best plane there and permit arbitrary values inside. This relaxes conservation and gives a lower bound on relative spatial error.

| Person | Fluid support error | Fluid speed¹ | Joint ratio² | Strain floor³ |
|---|---:|---:|---:|---:|
| A | 93.45% | 0.224 | 0.052 | 0.0116% |
| B | 92.68% | 4.228 | 0.644 | 0.3020% |
| C | 91.73% | 1.938 | 0.311 | 0.1129% |
| D | 91.40% | 1.785 | 0.230 | 0.1150% |
| E | 91.93% | 0.544 | 0.135 | 0.0311% |
| F | 92.06% | 0.877 | 0.166 | 0.0566% |

¹ Required component limit in mm/s to match a single observed coefficient with fluid alone. ² Minimum fraction of the assumed first moment for the linearized tissue-plus-fluid template match. ³ Separate lower bound on local axial strain under pure-tissue and small-strain assumptions. The columns answer distinct optimization questions.

### Step 22. Compare two optimization targets

For a scalar projection with edge weights c, incidence matrix D, capacities u and a node potential p, conservation permits a numerical upper certificate.

$$ Dq=0,\quad |q|\leq u\quad\Rightarrow\quad c^{\mathsf{T}}q\leq u^{\mathsf{T}}|c-D^{\mathsf{T}}p| $$

Indeed, subtracting the potential term changes the objective by zero. Bounding each remaining product by its capacity gives the inequality. At a 1 mm/s cap the fluid-only model can match three of six scalar targets. With tissue at 0.3 mm/s and fluid at 1 mm/s all six linearized templates scaled to their observed coefficients are feasible at the reference moment. At one tenth that moment only A remains feasible.

The strain bound is not imposed jointly. Regional cardiac-cycle strain measurements [10] cannot substitute for local sleep-time limits. A small nonzero fluid weight everywhere also invalidates the zero-support argument. These distinctions prompted a test without the observed coefficient.

## 16 | Freeze a mechanism before opening phase

### Step 23. Remove access to the answer

On 1,767 adjacent pairs in A–F, the mean signed EEG coefficient was −3.70 × 10⁻⁶. The cross-night magnitude prediction gave +2.15 × 10⁻⁵, leaving −2.52 × 10⁻⁵ after subtraction. The observed absolute group peak lay at −400 ms and dropping B or E changed the mean sign. Optimizing a spatial pattern to an already observed coefficient could hide that instability. The final experiment instead fixes a positive orientation and a single scale derived from the six absolute coefficients before testing three additional people.

| Information available in order | Allowed use | Local Git record |
|---|---|---|
| Rules before screening | Define eligibility and decision | e0975bb |
| Stage tables and file metadata | Select one scan per new person | bbac8cb |
| Anatomy, EEG, first 16 frames | Generate motion and controls | e6579a8 |
| Verified complete images | Extract only concurrent magnitude | 3ce3147 |
| All conditional estimates | Commit before phase scoring | f8880ff |
| Held-out phase | Score and retain the first verdict | 3bd5112 |

All twelve previously used people were excluded across sessions. The remaining inventory comprised 35 candidate rows across four people. One person's only simultaneous candidate had a stage duration equivalent to 503.8 volumes, outside the 0.05-volume tolerance. The other candidate lacked EEG. Among eligible scans, prefer at least 120 retained volumes and then the smaller file. No replacements followed outcome inspection.

| Person | MRI frames | EEG triggers | Eligible | Adjacent pairs | Voxels per pair |
|---|---:|---:|---:|---:|---:|
| N | 464 | 465 | 184 | 178 | 11,720 |
| O | 402 | 403 | 237 | 234 | 13,598 |
| P | 167 | 168 | 139 | 138 | 11,755 |

One terminal trigger per run remained unused, consistent with the dataset FAQ [2]. Stage duration matched the MRI header in all three. For O, the T1 registration check scored 0.38462 against 0.38749 for one deliberately displaced alignment. The warning preceded scoring and O stayed in the analysis.

> The local history documents chronology. It provides neither external preregistration nor a guarantee that an independent party controlled access.

## 17 | Two predictions with different inputs

### Step 24. Define the common response

Retain anterior locations more than three in-plane pixels from the foreground boundary on 24 candidate slices. Remove a plane per slice from the sine of each adjacent phase step. Call the resulting array y. For each slice, center the change in frontal EEG across pairs. Multiply by the deplaned field template from Section 14 and scale the product u so its mean square over all retained cells and pairs is one.

$$ \beta(y)=\langle y,u\rangle,\qquad \langle a,b\rangle=\frac{1}{K}\sum_{j=1}^{K}a_jb_j,\qquad \langle u,u\rangle=1 $$

Here K counts cell-pair entries within one person. This coefficient captures a single direction in the response array. The skill S compares the entire array with a zero prediction. Each participant receives equal weight in group means.

$$ S(y,z)=1-\frac{\|y-z\|^2}{\|y\|^2}=\frac{2\langle y,z\rangle-\langle z,z\rangle}{\langle y,y\rangle} $$

### Step 25. Predict without dynamic MRI input

For each person, maximize the positive theoretical projection of two conserved flows using their anatomical weights and EEG timing. Normalize EEG levels by the peak over eligible blocks at 250 Hz. Limit each velocity component to 1 mm/s for fluid and 0.3 mm/s for tissue. Scale both networks by min(1, b / capacity), where b = 0.000133191032 is the development median absolute coefficient. Form the complex mixture, take increments and deplane. Denote this prediction by A.

The scale factors for N, O and P were 0.12129, 0.07200 and 0.08017. All were below one. The rule nearly imposes the same β before any outcomes arrive. A diagnostic using local loops without amplitude matching was therefore added before complete images were acquired. The original acceptance rule remained unchanged.

### Step 26. Reconstruct from concurrent magnitude

Prediction B uses Section 9 with each person's static gradient and the development mean gain 0.4799091564. The full-image reader took absolute values for the selected frames. B and the mirrored-gradient control were saved before phase scoring. A+B was specified in advance. None of these operations changes the primary test of A.

## 18 | What survived the first reveal?

The sample contains 550 adjacent pairs and 6,890,282 cell-pair entries from three people. The effective evidence for transfer between people is bounded by those three people. The group scores below average participant scores. Repeated voxels, paired frames and temporal shifts do not enlarge the participant count.

![Figure 8. Squared-error reduction against zero for each participant. The two panels have different horizontal scales. The magnitude branch receives observations from the target acquisition.](figures/skill.png)

| Comparison | Mean skill | Positive people |
|---|---:|---:|
| A, EEG-driven circulation | 0.00722% | 3 / 3 |
| Plain field template with constant amplitude | 0.00333% | 3 / 3 |
| Unscaled local circulation | −0.01028% | 0 / 3 |
| A, reversed sign | −0.01656% | 0 / 3 |
| A, shifted by ten retained rows | 0.00030% | 1 / 3 |
| B, concurrent magnitude | 27.20777% | 3 / 3 |
| B, mirrored gradient | 1.00362% | 1 / 3 |
| B, reversed sign | −79.36275% | 0 / 3 |
| B, shifted by ten retained rows | −26.52522% | 0 / 3 |
| A + B | 27.21112% | 3 / 3 |

A met seven of eight conditions. Its mean skill was positive under every single omission and exceeded the simple template, reversal and shift. Its β error beat zero but narrowly lost to the constant forecast. B passed all six of its separate criteria. Omitting O left A at +0.00804% and B at +20.96%. The mirrored gradient still achieved +10.84% in O, a reason to preserve the registration warning.

> The primary test failed. The secondary result establishes predictive information in concurrent magnitude for this response and sample. It cannot replace the primary decision.

## 19 | Why a 65% improvement can mislead

### Step 27. Check individual errors before interpreting a mean

The table expresses β in millionths. A predicted a positive sign in all three people. Its predictions span only 6.01 × 10⁻¹² in the original units, while the largest observed coefficient is 2.72 times the smallest. The common scaling rule explains this collapse of variation.

| Person | Measured | A | B | A + B | Error after sum¹ |
|---|---:|---:|---:|---:|---:|
| N | 152.77 | 133.19 | 79.31 | 212.50 | −59.73 |
| O | 264.58 | 133.19 | 211.87 | 345.06 | −80.48 |
| P | 415.15 | 133.19 | 153.03 | 286.23 | +128.93 |
| Mean | 277.50 | 133.19 | 148.07 | 281.26 | −3.76 |

¹ Measured minus predicted. The absolute error improves for N and P and worsens for O. The signed average of three errors conceals substantial residuals in opposite directions.

### Step 28. Separate mean bias from variation

For person i, let eᵢ be the error in β. The squared loss separates exactly into the squared average error and the average squared deviation from it. The second term uses divisor n.

$$ \mathrm{MSE}(e)=\bar e^{\,2}+\frac{1}{n}\sum_i(e_i-\bar e)^2 $$

| Forecast | Squared bias | Centered error | Total MSE |
|---|---:|---:|---:|
| B | 16.75184 | 8.87483 | 25.62667 |
| A + B | 0.01415 | 8.87483 | 8.88898 |

All three columns use units of 10⁻⁹. Adding A reduces MSE by 65.31%. Adding b to B instead gives 8.88898354 × 10⁻⁹, compared with 8.88898302 × 10⁻⁹ for A+B. The centered error barely moves. This decomposition was performed after the reveal using stored moments. It explains the gain without fitting a corrective coefficient to these three people.

> A model can improve a group loss by correcting a common offset while leaving almost all between-person errors intact. A fair comparison needs a constant baseline derived before the test.

## 20 | What the scalar leaves out

### Step 29. Ask whether the spatial gain is also constant

For residual r = y − B, decompose the added prediction A into hu and a remainder orthogonal to u, where h = β(A). Expanding squared error gives two additive terms. The first is the exact gain obtainable along the EEG axis. The second measures the part invisible to β.

$$ \Delta S_{\parallel}=\frac{2h\beta(r)-h^2}{\langle y,y\rangle},\qquad \Delta S_{\perp}=S(y,A+B)-S(y,B)-\Delta S_{\parallel} $$

Across people the full increase was 0.003347 percentage points. A plain template with the development amplitude contributed 0.001317 points. The orthogonal part of A added 0.002030 points on average and was positive in all three. The absolute gain is small. This post hoc observation identifies a separate quantity to test on other data.

![Figure 9. Group coefficients at eleven prespecified EEG offsets. Each point is the mean of three signed projections. A small residual at zero coexists with a larger residual at other offsets.](figures/lags.png)

### Step 30. Separate two kinds of timing checks

The largest absolute group coefficient occurred at zero (+277.50 × 10⁻⁶), close to −500 ms (−275.07 × 10⁻⁶). B peaked at +100 ms. The residual after A+B was −3.76 × 10⁻⁶ at zero and −131.55 × 10⁻⁶ at −500 ms. Positive offsets sample EEG later. This grid cannot identify a biological latency.

In a separate comparison, shifting whole prediction rows against y ranked the unshifted B first out of 178, 234 and 138 positions. A ranked fourth, ninth and fourteenth. Row shifts can cross sleep gaps. Those rankings describe the data and are not significance probabilities.

## 21 | What the evidence permits

### An association can be real and its cause unresolved

The original field analysis [1] and the experiments reported here address different predictions. A weak association between magnitude and an EEG-derived field predictor can coexist with useful reconstruction of local phase from magnitude. The first calculation takes a signed projection on a prescribed spatial and temporal axis. The second uses a spatially varying transformation of multiple magnitude samples. Components orthogonal to the first axis can dominate the second calculation.

This distinction resolves an apparent contradiction. A quiet magnitude control in one projection does not imply that the entire magnitude image contains no information about phase. Conversely, reconstructing some phase variation from magnitude does not tell us how much of the source slope is neuronal. Even the mean signed residual after subtracting a predictor can grow, as it did in the six-person analysis.

### Why the biological interpretation remains open

A genuine current, movement in a gradient, displacement across a static spatial pattern and a shared acquisition disturbance can coexist. The anatomical proxy imposes a distribution of signal weights. Changing that distribution changes the feasible flows. A mathematical match to a template must also be distinguished from reproducing the time series, the EEG-generating physiology and the joint distribution of other sensors.

| Proposed inference | Evidence in this study |
|---|---|
| A reference gradient carries cross-night information | Supported on the specified increment endpoint |
| The motion model predicts individual EEG coupling | Failed the constant comparison |
| Fluid alone must produce the pattern | Unsupported by the restricted-support model |
| The scanner recorded the simulated velocities | Unmeasured |
| The original neural interpretation is false | Not established |

### The next discriminating observation

A separately calibrated motion measurement could constrain apparent displacement. Documented gradient moments could bound velocity-induced phase. In an ideal paired acquisition that changes the sign of the first moment while holding field evolution fixed, the odd component isolates a velocity term. A real experiment must also control concomitant changes in the sequence, posture and physiology. These are prospective conditions only.

> The strongest empirical result is conditional reconstruction. The strongest methodological result is the need to compare both the common offset and the variation left after removing it.

## A | Reproducibility and evidence map

The repository preserves the earlier endpoint failures, chronological decisions and derived tables. The entries below are relative to its root. The code uses Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1 and SimpleITK 2.6.0. Public images and EEG remain outside the tracked analysis. Dataset release [2] is pinned at d2514e77f6aec06b912ec366536d9bc08a62dc92.

| Sections | Primary record | Check |
|---|---|---|
| 4–5 | audit/evidence/first_volume.csv | Slice samples |
| 5 | invariance/evidence/comparison.csv | Cut dependence |
| 6 | results/counterexample.json | Synthetic branches |
| 7 | alternative/evidence/runs.csv | Pulse challenge |
| 8 | level3/evidence/results.csv | Calibration and transfer |
| 9–10 | level4/evidence/increments.csv | Response operators |
| 11 | level5/evidence/scores.csv | Two directions |
| 12 | level6/evidence/split.csv | Separate electrodes |
| 13–14 | level6/evidence/boundary.csv | Flow feasibility |
| 15 | level7/evidence/shape.csv | Support restriction |
| 15 | level7/evidence/limits.csv | Speed and strain |
| 16–18 | level8/evidence/verdict.json | First held-out scores |
| 19–20 | level8/evidence/split.json | Bias and orthogonal terms |
| 20 | level8/evidence/shifts.csv | All 2,200 shifts |

### Verification boundaries

The two final prediction ledgers precede phase scoring. Before the first ledger, the reader requested only the image header and 16 static frames from a compressed prefix. After full download the prefix and file digests were checked. Before the second ledger, the concurrent reader extracted magnitude only. A separate computation used angle subtraction and ordinary least squares on the same masks and clock. All ten branches agreed on skill to within 5.0 × 10⁻¹⁵.

Thirty-three isolated software replays checked score recomputation and state restoration. The discrete formal examples in the repository concern coordinate and control identities. The flow models, numerical solver, acquisition assumptions and empirical conclusions carry no blanket formal verification. All holdouts are local to this analysis of one public study.

## B | From chemistry to a measurable contrast

### A local expansion of a two-component echo

Consider a voxel in a rotating frame. Let f be the fraction of baseline signal assigned to a moving component and a its extra phase relative to the stationary component. Normalize the two real baseline weights to sum to one. This example omits baseline phase differences. Multiplication by the complex conjugate gives an exact magnitude identity.

$$ Z=1-f+f e^{ia},\qquad |Z|^2=1-4f(1-f)\sin^2(a/2) $$

Expanding about zero gives two distinct leading orders. A small angle can be detectable in phase while producing very little change in magnitude in that same ideal voxel.

$$ \arg Z=fa+O(a^3),\qquad 1-|Z|=\frac{f(1-f)}{2}a^2+O(a^4) $$

At f = 0.2 and a = 0.01 rad, the leading phase is 0.002 rad and the leading fractional magnitude loss is 0.000008. This illustration does not estimate either parameter in the data. A voxel containing a spatial edge can instead change intensity at first order through translation, as in Section 9. These mechanisms make different predictions for brightness.

### Which weight does an anatomical image supply?

Relaxation times reflect interactions of nuclear spins with their surroundings and with one another. Longitudinal recovery depends on T1. Transverse decay depends on T2, with additional dephasing contributing to the effective T2* in gradient echoes. Echo time, preparation and tissue environment therefore matter for relative complex contributions [6, 7]. A bright voxel in one sequence need not contribute the same weight in another.

The weight in Section 8 is a bounded contrast score, with percentiles computed inside each registered anatomy. It is neither a measured proton density nor a fitted relaxation time. Treating its zeros as strict exclusions turns a threshold in image processing into a physical constraint. Dilating the allowed support by two neighboring layers reduced the six error floors to 44.88–54.41%. Permitting all valid cells reduced them to zero.

> This sensitivity is a property of model support. It gives no evidence that fluid actually moved into a different region. No quantitative exchange rate, oxygenation change or chemical concentration was inferred.

## C | Numerical checks and decision rules

### What is supplied by each model?

The circulation grid uses 2.5 mm in-plane pitch and 2.4 mm slice spacing. Vertical capacity is proportional to local signal weight. Lateral capacity uses the smaller neighboring occupancy multiplied by 0.96, the ratio of face areas. Four boxes prohibit lateral passage across two internal cuts. This choice is independent of whether the anatomical image contains a real wall.

The linear objective assigns zero cost to hidden and lateral edges. For a retained vertical face i in slice j, let t be the normalized template, x the standardized EEG change, h the peak-normalized EEG level and K the number of cell-pair entries. At unit component speed in mm/s the corresponding projection weight is

$$ c_{ji}=\frac{\gamma M_1\,10^{-3}}{K}\,t_{ji}\sum_{\ell}x_{\ell j}\Delta h_{\ell j} $$

The sum is over consecutive eligible pairs. The first moment has SI units, hence the factor converting millimetres to metres. Solver checks compare feasible flow with the potential bound in Section 15. For the joint shape test, maximize template amplitude with separate conservation for each component and one free plane per slice. Rescaling the linear solutions and evaluating the full complex mixture gave coefficient errors below 4 × 10⁻¹⁰ across twelve configurations. Exact nonlinear shape equality remains unproved.

### Locked comparisons for the final cohort

| Test | Predefined conditions |
|---|---|
| Eligibility | At least three complete participants and consistent frame counts |
| A, voxel loss | Positive mean, positive after each omission, above sign reversal, shift and plain template |
| A, coefficient loss | Smaller mean squared error than both zero and the development constant |
| B, voxel loss | Positive mean and every person positive, above reversal, shift and reflected gradient |

Eligibility counts once in each decision. Skill comparisons use a 10⁻¹² tolerance. Scalar comparisons are strict. The β losses were 3.23827533 × 10⁻⁸ for A, 3.23827496 × 10⁻⁸ for the constant and 8.85640209 × 10⁻⁸ for zero. The first two are practically tied. Conditioning on the sign or reversing the model after scoring would answer a different question.

## D | References and data sources

[1] Anthropic. Magnetic fields from neuronal currents may directly shift MRI phase during human sleep slow waves. Claude Conjectures, no. 233. [Public analysis and limitations](https://conjectures.claude.com/genome-gazing/233).

[2] Picchioni D, Duyn JH, de Zwart JA. AMRI 16-N-0031 sleep1. OpenNeuro, dataset ds005127, release 2.0.3. [doi.org/10.18112/openneuro.ds005127.v2.0.3](https://doi.org/10.18112/openneuro.ds005127.v2.0.3). [Versioned repository and FAQ](https://github.com/OpenNeuroDatasets/ds005127/tree/2.0.3).

[3] Moehlman TM et al. All-night functional magnetic resonance imaging sleep studies. Journal of Neuroscience Methods. 2019, 316, 83–98. [doi.org/10.1016/j.jneumeth.2018.09.019](https://doi.org/10.1016/j.jneumeth.2018.09.019).

[4] Buzsáki G, Anastassiou CA, Koch C. The origin of extracellular fields and currents — EEG, ECoG, LFP and spikes. Nature Reviews Neuroscience. 2012, 13, 407–420. [doi.org/10.1038/nrn3241](https://doi.org/10.1038/nrn3241).

[5] Fultz NE et al. Coupled electrophysiological, hemodynamic, and cerebrospinal fluid oscillations in human sleep. Science. 2019, 366, 628–631. [doi.org/10.1126/science.aax5440](https://doi.org/10.1126/science.aax5440).

[6] Grover VPB et al. Magnetic resonance imaging. Principles and techniques. Lessons for clinicians. Journal of Clinical and Experimental Hepatology. 2015, 5, 246–255. [doi.org/10.1016/j.jceh.2015.08.001](https://doi.org/10.1016/j.jceh.2015.08.001).

[7] Shmueli K et al. The contribution of chemical exchange to MRI frequency shifts in brain tissue. Magnetic Resonance in Medicine. 2011, 65, 35–43. [doi.org/10.1002/mrm.22604](https://doi.org/10.1002/mrm.22604).

[8] Nayak KS et al. Cardiovascular magnetic resonance phase contrast imaging. Journal of Cardiovascular Magnetic Resonance. 2015, 17, 71. [doi.org/10.1186/s12968-015-0172-7](https://doi.org/10.1186/s12968-015-0172-7).

[9] Liu J et al. Effect of head motion on MRI B₀ field distribution. Magnetic Resonance in Medicine. 2018, 80, 2538–2548. [doi.org/10.1002/mrm.27339](https://doi.org/10.1002/mrm.27339).

[10] Heidari Pahlavian S et al. Regional quantification of brain tissue strain using displacement-encoding with stimulated echoes magnetic resonance imaging. Journal of Biomechanical Engineering. 2018, 140(8). [doi.org/10.1115/1.4040227](https://doi.org/10.1115/1.4040227).

[11] Zahorodnii A. Volume-start timing lost most of an added MRI phase slope in sleep scans on one scanner. Sciscape, 2026. [Technical report on clock alignment](https://sciscape.io/p/ab19e01ae7ed29101db16ed83d712dd79b6d72969147b8dfbee4b8ea38716995).

> Attribution. Derived analyses and graphics use [2] under the attribution terms in the release LICENSE, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing, simulations, interpretations and any errors in this report are separate from the dataset authors' work.
