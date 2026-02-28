# File Name: geant4_batch_automator.py

import os
import pandas as pd
import subprocess
import re
import time

# ==========================================
# 0. User Configuration (Modify these!)
# ==========================================
BASE_DIR = os.getcwd()
INPUT_FILE = os.path.join(BASE_DIR, "Geant4_Batch_Targets_Top50.csv")
MAIN_OUTPUT_DIR = os.path.join(BASE_DIR, "Geant4_Simulation_Results")

# 💡 Replace this with the actual command to run your Geant4 app
# Example: "./myShieldingApp" or "build/myShieldingApp"
GEANT4_EXECUTABLE = "./your_geant4_executable_here" 
NUMBER_OF_EVENTS = 100000  # Number of primary particles (Fe-56) to simulate

# ==========================================
# 1. Helper Functions for Directory Safety
# ==========================================
def sanitize_filename(name):
    """Removes spaces, slashes, and special characters to make safe folder names."""
    name = str(name).strip()
    name = re.sub(r'[\/\\]', '_', name) # Replace slashes with underscores
    name = re.sub(r'[^a-zA-Z0-9_\-\.]', '', name) # Remove special characters
    return name

def create_macro_file(folder_path, material_name, density, formula, i_value):
    """Generates a custom Geant4 macro (.mac) file for each material."""
    macro_path = os.path.join(folder_path, "run_batch.mac")
    
    # 💡 You may need to modify these macro commands to match your specific Geant4 UI commands
    macro_content = f"""/control/verbose 0
/run/verbose 0
/event/verbose 0
/tracking/verbose 0

# Custom Material Definition injected by Python
/customMat/setName {material_name}
/customMat/setDensity {density} g/cm3
/customMat/setFormula {formula}
/customMat/setMeanExcitationEnergy {i_value} eV

# Update geometry and run simulation
/run/reinitializeGeometry
/run/beamOn {NUMBER_OF_EVENTS}
"""
    with open(macro_path, "w") as f:
        f.write(macro_content)
    
    return macro_path

# ==========================================
# 2. Main Batch Execution Loop
# ==========================================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: Cannot find {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)
    total_materials = len(df)
    
    print("="*60)
    print(f"🚀 INITIALIZING GEANT4 BATCH AUTOMATION ({total_materials} Materials)")
    print(f"Target Directory: {MAIN_OUTPUT_DIR}")
    print("="*60)

    # Create the root results directory
    os.makedirs(MAIN_OUTPUT_DIR, exist_ok=True)

    success_count = 0

    for index, row in df.iterrows():
        raw_group = row['Structural_Group']
        raw_name = row['Name']
        formula = row['Formula']
        density = row['Density']
        i_value = row['AI_Predicted_I_eV']
        
        # Sanitize strings to create valid OS folder names
        # e.g., "Cycloaliphatic / Alkene" -> "Cycloaliphatic_Alkene"
        safe_group = sanitize_filename(raw_group)
        safe_name = sanitize_filename(raw_name)
        
        # Build the hierarchical directory path
        target_dir = os.path.join(MAIN_OUTPUT_DIR, safe_group, safe_name)
        os.makedirs(target_dir, exist_ok=True)
        
        print(f"\n[{index+1}/{total_materials}] Simulating: {raw_name} ({formula})")
        print(f" └─ Output Route: {safe_group} / {safe_name} /")

        # Create the Geant4 macro file inside the specific material's folder
        macro_file = create_macro_file(target_dir, safe_name, density, formula, i_value)
        
        # Define where the standard terminal output should be saved
        log_file_path = os.path.join(target_dir, "simulation_terminal.log")
        
        # Execute Geant4!
        try:
            with open(log_file_path, "w") as log_file:
                # We change the Current Working Directory (cwd) to the target_dir
                # This guarantees that all Geant4 output files (like .root or .csv) 
                # are automatically saved directly into this specific folder!
                process = subprocess.Popen(
                    [GEANT4_EXECUTABLE, macro_file],
                    cwd=target_dir, 
                    stdout=log_file,
                    stderr=subprocess.STDOUT
                )
                process.wait() # Wait for the simulation to finish before starting the next one
                
            success_count += 1
            print(f" └─ ✅ Completed successfully. Results saved in directory.")
            
        except Exception as e:
            print(f" └─ ❌ FAILED to run Geant4 for {raw_name}. Error: {e}")
            
        # Optional: slight pause to let OS clear memory/threads
        time.sleep(1)

    print("\n" + "="*60)
    print(f"🎉 BATCH COMPLETE! {success_count} out of {total_materials} materials simulated.")
    print(f"All ROOT/CSV files are neatly organized inside: {MAIN_OUTPUT_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()