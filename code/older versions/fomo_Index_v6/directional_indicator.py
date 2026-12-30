import numpy as np
import pandas as pd

from config import DIRECTIONAL_WEIGHTS


def calculate_directional_indicator(df):

    df = df.copy()

    # -----------------------------------------
    # 1. Calculate individual directional values
    # -----------------------------------------

    # Momentum direction (-1 to +1)
    df["Momentum_Direction"] = (
        pd.to_numeric(
            df["Momentum_Normalized"],
            errors="coerce"
        )
        .clip(-1, 1)
        .fillna(0)
    )

    # Acceleration direction (-1 to +1)
    df["Acceleration_Direction"] = (
        pd.to_numeric(
            df["Acceleration_Normalized"],
            errors="coerce"
        )
        .clip(-1, 1)
        .fillna(0)
    )

    # High proximity direction (-1 to +1)
    # 0.90 is the assumed neutral reference
    df["HighProximity_Direction"] = (
        (
            pd.to_numeric(
                df["HighProximity"],
                errors="coerce"
            ) - 0.90
        ) / 0.10
    ).clip(-1, 1).fillna(0)

    # -----------------------------------------
    # 2. Initialise directional weights
    # -----------------------------------------

    for indicator, weight in DIRECTIONAL_WEIGHTS.items():

        weight_column = f"{indicator}_Direction_Weight"

        # Preserve existing weights if available
        if weight_column not in df.columns:
            df[weight_column] = weight
        else:
            df[weight_column] = (
                pd.to_numeric(
                    df[weight_column],
                    errors="coerce"
                ).fillna(weight)
            )

    # -----------------------------------------
    # 3. Calculate weighted contributions
    # -----------------------------------------

    for indicator in DIRECTIONAL_WEIGHTS:

        df[f"{indicator}_Direction_Score"] = (
            df[f"{indicator}_Direction"]
            * df[f"{indicator}_Direction_Weight"]
        )

    # -----------------------------------------
    # 4. Calculate raw directional indicator
    # -----------------------------------------

    direction_columns = [
        f"{indicator}_Direction_Score"
        for indicator in DIRECTIONAL_WEIGHTS
    ]

    df["Raw_Directional_Signal"] = (
        df[direction_columns].sum(axis=1)
    )

    # -----------------------------------------
    # 5. Enforce directional range
    # -----------------------------------------

    raw_direction = df["Raw_Directional_Signal"]

    df["Directional_Indicator"] = np.where(
        raw_direction >= 0,
        np.maximum(raw_direction, 0.01),
        np.minimum(raw_direction, -0.01)
    )

    df["Directional_Indicator"] = (
        df["Directional_Indicator"].clip(-1, 1)
    )

    return df


def calculate_directional_fomo(df):

    df = df.copy()

    # Existing FOMO score is currently -100 to +100.
    # Use its magnitude as a temporary intensity measure.

    fomo_intensity = (
        pd.to_numeric(
            df["FOMO_Score"],
            errors="coerce"
        )
        .abs()
        .clip(0, 100)
    )

    df["Directional_FOMO"] = (
        fomo_intensity
        * df["Directional_Indicator"]
    ).clip(-100, 100)

    return df