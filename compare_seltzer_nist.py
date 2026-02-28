"""Compare Seltzer 1982 data from train_data_cleaned.csv against NIST ESTAR I-values."""
import csv

# Read Seltzer data
seltzer = []
with open("train_data_cleaned.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["Source"].strip() == "Seltzer 1982":
            seltzer.append(row)

# Read NIST data
nist = []
with open("test/NIST_ESTAR_I_values.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        nist.append(row)

# Build NIST lookup by uppercased name
nist_by_name = {}
for row in nist:
    nist_by_name[row["Name"].strip().upper()] = row

# Manual name mapping: Seltzer name -> NIST name (uppercase)
name_map = {
    "Acetone": "ACETONE",
    "Acetylene": "ACETYLENE",
    "Adenine": "ADENINE",
    "Alanine": "ALANINE",
    "Aluminum oxide": "ALUMINUM OXIDE",
    "Amber": "AMBER",
    "Ammonia": "AMMONIA",
    "Aniline": "ANILINE",
    "Anthracene": "ANTHRACENE",
    "Bakelite": "BAKELITE",
    "Barium fluoride": "BARIUM FLUORIDE",
    "Barium sulfate": "BARIUM SULFATE",
    "Benzene": "BENZENE",
    "Beryllium oxide": "BERYLLIUM OXIDE",
    "Bismuth germanium oxide": "BISMUTH GERMANIUM OXIDE",
    "Boron carbide": "BORON CARBIDE",
    "Boron oxide": "BORON OXIDE",
    "Butane": "BUTANE",
    "n-butyl alcohol": "N-BUTYL ALCOHOL",
    "Cadmium telluride": "CADMIUM TELLURIDE",
    "Cadmium tungstate": "CADMIUM TUNGSTATE",
    "Calcium fluoride": "CALCIUM FLUORIDE",
    "Calcium oxide": "CALCIUM OXIDE",
    "Calcium carbonate": "CALCIUM CARBONATE",
    "Calcium sulfate": "CALCIUM SULFATE",
    "Calcium tungstate": "CALCIUM TUNGSTATE",
    "Carbon dioxide": "CARBON DIOXIDE",
    "Carbon tetrachloride": "CARBON TETRACHLORIDE",
    "Cellulose acetate": "CELLULOSE ACETATE, CELLOPHANE",
    "Cellulose acetate butyrate": "CELLULOSE ACETATE BUTYRATE",
    "Cellulose nitrate": "CELLULOSE NITRATE",
    "Cesium fluoride": "CESIUM FLUORIDE",
    "Cesium iodide": "CESIUM IODIDE",
    "Chlorobenzene": "CHLOROBENZENE",
    "Chloroform": "CHLOROFORM",
    "Cyclohexane": "CYCLOHEXANE",
    "1,2-dichlorobenzene": "1,2-DICHLOROBENZENE",
    "Dichlorodiethyl ether": "DICHLORODIETHYL ETHER",
    "1,2-dichloroethane": "1,2-DICHLOROETHANE",
    "Diethyl ether": "DIETHYL ETHER",
    "N,N-dimethyl formamide": "N,N-DIMETHYL FORMAMIDE",
    "Dimethyl sulfoxide": "DIMETHYL SULFOXIDE",
    "Ethane": "ETHANE",
    "Ethyl alcohol": "ETHYL ALCOHOL",
    "Ethyl cellulose": "ETHYL CELLULOSE",
    "Ethylene": "ETHYLENE",
    "Ferric oxide": "FERRIC OXIDE",
    "Ferroboride": "FERROBORIDE",
    "Ferrous oxide": "FERROUS OXIDE",
    "Freon-12": "FREON-12",
    "Freon-12B2": "FREON-12B2",
    "Freon-12B2": "FREON-12B2",
    "Freon-13": "FREON-13",
    "Freon-13B1": "FREON-13B1",
    "Freon-13I1": "FREON-13I1",
    "Gadolinium oxysulfide": "GADOLINIUM OXYSULFIDE",
    "Gallium arsenide": "GALLIUM ARSENIDE",
    "Glucose, dextrose": "GLUCOSE",
    "Glutamine": "GLUTAMINE",
    "Glycerol": "GLYCEROL",
    "Guanine": "GUANINE",
    "Gypsum, plaster of paris": "GYPSUM, PLASTER OF PARIS",
    "N-heptane": "N-HEPTANE",
    "N-Hexane": "N-HEXANE",
    "Kapton": "KAPTON POLYIMIDE FILM",
    "Lanthanum oxybromide": "LANTHANUM OXYBROMIDE",
    "Lanthanum oxysulfide": "LANTHANUM OXYSULFIDE",
    "Lead oxide": "LEAD OXIDE",
    "Lithium amide": "LITHIUM AMIDE",
    "Lithium carbonate": "LITHIUM CARBONATE",
    "Lithium fluoride": "LITHIUM FLUORIDE",
    "Lithium hydride": "LITHIUM HYDRIDE",
    "Lithium oxide": "LITHIUM OXIDE",
    "Lithium iodide": "LITHIUM IODIDE",
    "Lithium tetraborate": "LITHIUM TETRABORATE",
    "Magnesium carbonate": "MAGNESIUM CARBONATE",
    "Magnesium fluoride": "MAGNESIUM FLUORIDE",
    "Magnesium oxide": "MAGNESIUM OXIDE",
    "Magnesium tetraborate": "MAGNESIUM TETRABORATE",
    "Mercuric iodide": "MERCURIC IODIDE",
    "Methane": "METHANE",
    "Methanol": "METHANOL",
    "Napthalene": "NAPHTHALENE",
    "Nitrobenzene": "NITROBENZENE",
    "Nitrous oxide": "NITROUS OXIDE",
    "Nylon, type 6": "NYLON, TYPE 6 AND TYPE 6/6",
    "Nylon, type 6/10": "NYLON, TYPE 6/10",
    "Nylon, type 11": "NYLON, TYPE 11 (RILSAN)",
    "Octane": "OCTANE, LIQUID",
    "Paraffin wax": "PARAFFIN WAX",
    "N-pentane": "N-PENTANE",
    "Plutonium dioxide": "PLUTONIUM DIOXIDE",
    "Polyacrylonitrile": "POLYACRYLONITRILE",
    "Polycarbonate": "POLYCARBONATE (MAKROLON, LEXAN)",
    "Polychlorostyrene": "POLYCHLOROSTYRENE",
    "Polyethylene": "POLYETHYLENE",
    "Mylar": "POLYETHYLENE TEREPHTHALATE (MYLAR)",
    "Polymethyl methacrylate": "POLYMETHYL METHACRALATE (LUCITE, PERSPEX, PLEXIGLASS)",
    "Polyoxymethylene": "POLYOXYMETHYLENE",
    "Polypropylene": "POLYPROPYLENE",
    "Polystyrene": "POLYSTYRENE",
    "Teflon": "POLYTETRAFLUOROETHYLENE (TEFLON)",
    "Polytrifluorochloroethylene": "POLYTRIFLUOROCHLOROETHYLENE",
    "Polyvinyl acetate": "POLYVINYL ACETATE",
}

# For unnamed rows, map by formula
formula_map = {
    "C2H3OH": "POLYVINYL ALCOHOL",
    "C8H13O2": "POLYVINYL BUTYRAL",
    "C2H3Cl": "POLYVINYL CHLORIDE",
    "C2H2Cl2": "POLYVINYLIDENE CHLORIDE, SARAN",
    "C2H2F2": "POLYVINYLIDENE FLUORIDE",
    "C6H9NO": "POLYVINYL PYRROLIDONE",
    "KI": "POTASSIUM IODIDE",
    "K2O": "POTASSIUM OXIDE",
    "C3H7OH": "N-PROPYL ALCOHOL",
    "C5H5N": "PYRIDINE",
    "C4H8": "RUBBER, BUTYL",
    "C5H8": "RUBBER, NATURAL",
    "C4H5Cl": "RUBBER, NEOPRENE",
    "SiO2": "SILICON DIOXIDE",
    "AgBr": "SILVER BROMIDE",
    "AgCl": "SILVER CHLORIDE",
    "AgI": "SILVER IODIDE",
    "Na2CO3": "SODIUM CARBONATE",
    "NaI": "SODIUM IODIDE",
    "Na2O": "SODIUM MONOXIDE",
    "NaNO3": "SODIUM NITRATE",
    "C14H12": "STILBENE",
    "C12H22O11": "SUCROSE",
    "C18H10": "TERPHENYL",
    "C2Cl4": "TETRACHLOROETHYLENE",
    "TlCl": "THALLIUM CHLORIDE",
    "TiO2": "TITANIUM DIOXIDE",
    "C7H8": "TOLUENE",
    "C2HCl3": "TRICHLOROETHYLENE",
    "C6H15PO4": "TRIETHYL PHOSPHATE",
    "WF6": "TUNGSTEN HEXAFLUORIDE",
    "UC2": "URANIUM DICARBIDE",
    "UC": "URANIUM MONOCARBIDE",
    "UO2": "URANIUM OXIDE",
    "CON2H4": "UREA",
    "C5H11NO2": "VALINE",
    "C5H2F8": "VITON FLUOROELASTOMER",
    "C8H10": "XYLENE",
}

# Special cases: compounds with both gas and liquid
special_matches = {
    ("C3H8", "gas"): "PROPANE",
    ("C3H8", "liquid"): "PROPANE, LIQUID",
    ("H2O", "liquid"): "WATER, LIQUID",
    ("H2O", "gas"): "WATER VAPOR",
}

print(f"{'Seltzer Name':<42} {'St':<6} {'Seltzer_rho':>11} {'NIST_rho':>12} {'d_rho':>10} {'Seltzer_I':>10} {'NIST_I':>8} {'dI':>8} {'Flag'}")
print("=" * 130)

matched = 0
density_diff_count = 0
I_diff_count = 0
density_diffs = []
I_diffs = []
unmatched = []

for row in seltzer:
    sname = row["Name"].strip()
    formula = row["Formula"].strip()
    state = row["State"].strip()
    s_density = float(row["Density"])
    s_I = float(row["I_exp"])

    nist_name = None

    # 1. Try special matches (formula+state)
    key = (formula, state)
    if key in special_matches:
        nist_name = special_matches[key]
    # 2. Try name mapping
    elif sname and sname in name_map:
        nist_name = name_map[sname]
    # 3. Try formula mapping for unnamed rows
    elif (not sname) and formula in formula_map:
        nist_name = formula_map[formula]
    # 4. Try direct uppercase match
    elif sname:
        candidate = sname.upper()
        if candidate in nist_by_name:
            nist_name = candidate

    if nist_name and nist_name in nist_by_name:
        nist_row = nist_by_name[nist_name]
        n_density = float(nist_row["Density (g/cm3)"])
        n_I = float(nist_row["Mean Excitation Energy I (eV)"])

        d_rho = s_density - n_density
        d_I = s_I - n_I

        flags = []
        if abs(d_rho / n_density) > 0.005:  # >0.5% relative difference
            flags.append("rho")
            density_diff_count += 1
            density_diffs.append((sname or f"[{formula}]", state, s_density, n_density, d_rho))
        if abs(d_I) > 0.05:
            flags.append("I")
            I_diff_count += 1
            I_diffs.append((sname or f"[{formula}]", state, s_I, n_I, d_I))

        flag_str = ",".join(flags) if flags else "OK"

        display_name = sname if sname else f"[{formula}]"
        print(f"{display_name:<42} {state:<6} {s_density:>11.6f} {n_density:>12.6f} {d_rho:>+10.6f} {s_I:>10.1f} {n_I:>8.1f} {d_I:>+8.1f} {flag_str}")

        matched += 1
    else:
        display_name = sname if sname else f"[{formula}]"
        unmatched.append((display_name, formula, state))

print(f"\n{'='*130}")
print(f"\n=== SUMMARY ===")
print(f"Total Seltzer 1982 compounds: {len(seltzer)}")
print(f"Matched to NIST ESTAR:        {matched}")
print(f"Unmatched:                     {len(unmatched)}")

print(f"\n--- Density mismatches (|relative diff| > 0.5%) : {density_diff_count} ---")
if density_diffs:
    for name, st, sd, nd, dd in density_diffs:
        pct = dd / nd * 100
        print(f"  {name:<40} {st:<8} Seltzer={sd:.6f}  NIST={nd:.6f}  diff={dd:+.6f} ({pct:+.2f}%)")

print(f"\n--- I-value mismatches (|dI| > 0.05 eV) : {I_diff_count} ---")
if I_diffs:
    for name, st, si, ni, di in I_diffs:
        pct = di / ni * 100
        print(f"  {name:<40} {st:<8} Seltzer={si:.1f}  NIST={ni:.1f}  diff={di:+.1f} eV ({pct:+.2f}%)")

if unmatched:
    print(f"\n--- Unmatched Seltzer entries ({len(unmatched)}) ---")
    for n, f, s in unmatched:
        print(f"  {n:<40} {f:<20} {s}")
