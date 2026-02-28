# 🚀 Geant4 Space Radiation Shielding Benchmarking Masterplan (Tier 1 Target)

## 1. Geometry and Material Definition (`DetectorConstruction.cc`)

Move beyond simple thickness comparisons and simulate practical spacecraft multi-layer structures based on **Equal Areal Density ($g/cm^2$)**.

* **Baseline 1 (Standard Metal):** * Material: Aluminum 2219 alloy (the aerospace standard structural frame).
* **Baseline 2 (Standard Composite):** * Material: Commercial epoxy-based CFRP (65% Carbon Fiber + 35% standard epoxy resin).
* **Proposed Material (AI-Optimized Composite):** * Material: AI-discovered CFRP (65% Carbon Fiber + 35% AI-optimized resin).
* **Core Logic:** Do not rely on Geant4's default `AddMaterial` function for the composite mixture. Instead, explicitly calculate the theoretical $I$-value based on the mass fractions ($W_f$, $W_m$) and forcibly override it using `SetMeanExcitationEnergy()`.


* **Manufacturing Defect Simulation (Engineering Detail):** * Set the density of all CFRP blocks to 98% of their theoretical density (assuming a 2% void fraction) to reflect the realistic limitations of the autoclave curing process.
* **Human Phantom:** * Place a 30 cm-thick Water Box immediately behind the shielding blocks to simulate the human body.

## 2. Physics List Setup (`PhysicsList.cc`)

Activate the highest precision physics models to perfectly track extreme particle interactions and secondary particles (especially neutrons) in the space environment.

* **Hadronic Physics:** `QGSP_BIC_HP`
* *Rationale:* Provides the most accurate simulation of proton and heavy ion fragmentation, as well as the generation and transport of high-precision (HP) low-energy neutrons.


* **Electromagnetic (EM) Physics:** `G4EmStandardPhysics_option4`
* *Rationale:* A state-of-the-art EM model for medical and space applications, essential for precisely tracking Bremsstrahlung X-rays generated within the CFRP.



## 3. Primary Generator Setup (`PrimaryGeneratorAction.cc`)

Discard mono-energetic beams and directly inject the particle spectra of the actual space environment.

* **Source 1: Galactic Cosmic Ray (GCR) Protons**
* *Energy:* Continuous spectrum from 10 MeV to 10 GeV.
* *Implementation:* Import GCR proton flux data (based on Solar Minimum) from SPENVIS as a CSV file, and probabilistically sample the energy to generate the incident beam.


* **Source 2: High-Z and Energy (HZE) Particles**
* *Particle:* Iron ion (Fe-56).
* *Energy:* 1 GeV/nucleon.
* *Purpose:* To demonstrate that the AI-discovered material (composed of light elements) produces significantly fewer fragmentation byproducts compared to heavy metals like Al.



## 4. Data Scoring and Analysis (`SteppingAction.cc` & `EventAction.cc`)

Go beyond extracting the Bragg curve; calculate the ultimate metric: **Effective Dose** in Sieverts (Sv).

* **Particle-ID Filtering for Energy Deposition:**
* When recording the energy deposited inside the Water Phantom, use `Track->GetDefinition()` to classify and separately store whether the energy comes from primary protons, secondary neutrons, or photons (X-rays).


* **Applying Radiation Weighting Factors ($W_R$):**
* Instead of reporting simple absorbed dose (Gy), multiply by the energy-dependent weighting factors for neutrons (up to a factor of 20) according to the ICRP 103 recommendations to convert the values to effective dose (Sv).


* **Final Outputs (Figures 4 & 5 for the Manuscript):**
* Depth-dose distribution graphs inside the phantom for each material (Al vs. Commercial CFRP vs. AI-CFRP).
* The decisive data proving: *"The AI-optimized composite shield reduced the total secondary neutron effective dose by X% compared to the equal-mass aluminum baseline."*


