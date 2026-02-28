#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4SystemOfUnits.hh"

// ... (other necessary includes) ...

G4VPhysicalVolume* DetectorConstruction::Construct()
{
    // =========================================================================
    // 1. Element Definition
    // =========================================================================
    G4double a, z, density;
    G4String name, symbol;

    G4Element* elH = new G4Element(name="Hydrogen", symbol="H", z=1., a=1.008*g/mole);
    G4Element* elC = new G4Element(name="Carbon",   symbol="C", z=6., a=12.011*g/mole);
    G4Element* elO = new G4Element(name="Oxygen",   symbol="O", z=8., a=15.999*g/mole);

    // =========================================================================
    // 2. Material Definition: The AI-Discovered Resin (2,4-di(nonyl)phenol)
    // =========================================================================
    // Formula: C24H42O, Predicted Density: 0.9120 g/cm^3
    density = 0.9120 * g/cm3;
    G4Material* AI_Resin = new G4Material("AI_Resin", density, 3);
    AI_Resin->AddElement(elC, 24);
    AI_Resin->AddElement(elH, 42);
    AI_Resin->AddElement(elO, 1);

    // ⭐ CRITICAL DEFENSE 1: Overriding the internal Bragg Additivity Rule ⭐
    // Geant4 calculates I-value internally based on elemental composition, which we 
    // proved is inaccurate for complex polymers due to phase/bonding effects.
    // We explicitly inject the AI-predicted I-value (60.56 eV) here.
    AI_Resin->GetIonisation()->SetMeanExcitationEnergy(60.56 * eV);

    // =========================================================================
    // 3. Material Definition: Aerospace Grade Carbon Fiber
    // =========================================================================
    density = 1.75 * g/cm3;
    G4Material* CarbonFiber = new G4Material("CarbonFiber", density, 1);
    CarbonFiber->AddElement(elC, 1);
    // Note: Default I-value for Carbon (approx. 81 eV) will be used.

    // =========================================================================
    // 4. Material Definition: The Proposed AI-CFRP Composite (Reviewer B Defense)
    // =========================================================================
    // Aerospace standard: 65% Fiber Mass Fraction (W_f), 35% Resin Mass Fraction (W_m)
    G4double W_f = 0.65;
    G4double W_m = 0.35;
    
    // Theoretical density calculation: 1 / (W_f/rho_f + W_m/rho_m)
    G4double rho_theoretical = 1.0 / ( (W_f / (1.75*g/cm3)) + (W_m / (0.9120*g/cm3)) ); 
    // rho_theoretical is approx 1.324 g/cm^3

    // ⭐ CRITICAL DEFENSE 2: Realistic Manufacturing Defect (Void Fraction) ⭐
    // Assuming 2% void fraction from autoclave curing process to ensure realistic modeling.
    G4double void_fraction = 0.02;
    G4double rho_actual = rho_theoretical * (1.0 - void_fraction); 
    // rho_actual is approx 1.298 g/cm^3

    G4Material* AI_CFRP = new G4Material("AI_CFRP", rho_actual, 2);
    AI_CFRP->AddMaterial(CarbonFiber, W_f);
    AI_CFRP->AddMaterial(AI_Resin,    W_m);
    // Geant4 will now correctly calculate the macroscopic I-value of the composite 
    // using the overridden 60.56 eV of the resin and the carbon fiber.

    // =========================================================================
    // 5. Baseline Materials for Comparison (NIST Manager)
    // =========================================================================
    G4NistManager* nist = G4NistManager::Instance();
    G4Material* Al_Alloy = nist->FindOrBuildMaterial("G4_Al"); // Baseline 1: Aluminum
    G4Material* Water    = nist->FindOrBuildMaterial("G4_WATER"); // Phantom material

    // =========================================================================
    // 6. Geometry Definition: Equal Areal Density Target (Reviewer B Defense)
    // =========================================================================
    // To prove true mass-saving efficiency, we must compare shields with the same Areal Density.
    // Let's set a target Areal Density of 5.0 g/cm^2 (typical for moderate shielding).
    G4double target_areal_density = 5.0 * (g/cm2);

    // Calculate physical thickness required for each material
    G4double thickness_Al      = target_areal_density / Al_Alloy->GetDensity(); // ~1.85 cm
    G4double thickness_AI_CFRP = target_areal_density / AI_CFRP->GetDensity();  // ~3.85 cm

    // Geometry parameters
    G4double targetXY = 20.0 * cm;
    G4double phantomZ = 30.0 * cm; // 30cm water phantom representing a human body

    // ---------------------------------------------------------
    // Build AI-CFRP Shield Block (You can swap this with Al_Alloy via macro)
    // ---------------------------------------------------------
    G4Box* solidShield = new G4Box("Shield", targetXY/2, targetXY/2, thickness_AI_CFRP/2);
    G4LogicalVolume* logicShield = new G4LogicalVolume(solidShield, AI_CFRP, "Shield");
    // Place shield at the origin
    new G4PVPlacement(0, G4ThreeVector(0,0,0), logicShield, "Shield", logicWorld, false, 0, true);

    // ---------------------------------------------------------
    // Build Water Phantom (Placed immediately behind the shield)
    // ---------------------------------------------------------
    G4double phantom_Z_position = (thickness_AI_CFRP/2) + (phantomZ/2) + 0.1*mm; // 0.1mm gap
    G4Box* solidPhantom = new G4Box("Phantom", targetXY/2, targetXY/2, phantomZ/2);
    G4LogicalVolume* logicPhantom = new G4LogicalVolume(solidPhantom, Water, "Phantom");
    new G4PVPlacement(0, G4ThreeVector(0, 0, phantom_Z_position), logicPhantom, "Phantom", logicWorld, false, 0, true);

    return physWorld;
}