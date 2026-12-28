import pandas as pd

def export_motor_samples(path, samples):
    rows = []

    for elapsed, setpoints, speeds, currents, slips in samples:

        row = {"t, s" : elapsed}

        for i, motor in enumerate(("m1", "m2", "m3")):

            row[f"{motor}setvel"] = setpoints[i]
            row[f"{motor}vel"] = speeds[i]
            row[f"{motor}cur"] = currents[i]
            row[f"{motor}slip"] = slips[i]

        rows.append(row)

    pd.DataFrame(rows).to_csv(path, index = False, encoding = "utf-8")

