"""Turn race results into model inputs. Every input uses only earlier races."""
import pandas as pd


def build_features(df):
    df = df.sort_values(["season", "round"]).reset_index(drop=True)
    df["won"] = (df["position"] == 1).astype(int)   # target: did this driver win?
    df.loc[df["grid"] == 0, "grid"] = 20            # pit lane starts count as last place
    df["is_pole"] = (df["grid"] == 1).astype(int)

    def past(group, column, how):
        return df.groupby(group)[column].transform(lambda s: how(s.shift(1)))

    df["driver_form"] = past("driver", "position", lambda s: s.rolling(5, min_periods=1).mean())
    df["driver_wins"] = past("driver", "won", lambda s: s.rolling(10, min_periods=1).sum())
    df["driver_points"] = past("driver", "points", lambda s: s.rolling(5, min_periods=1).sum())

    # team form and wins, counted once per race
    team = (df.groupby(["constructor", "season", "round"], as_index=False)
            .agg(finish=("position", "mean"), wins=("won", "sum")))
    by_team = team.groupby("constructor")
    team["team_form"] = by_team["finish"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    team["team_wins"] = by_team["wins"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    df = df.merge(team[["constructor", "season", "round", "team_form", "team_wins"]],
                  on=["constructor", "season", "round"], how="left")

    # reliability: how often the driver recently failed to finish
    status = df["status"].fillna("")
    finished = status.isin(["Finished", "Lapped"]) | status.str.startswith("+")
    df["dnf"] = (~finished).astype(int).where(df["position"].notna())
    df["dnf_rate"] = past("driver", "dnf", lambda s: s.rolling(10, min_periods=1).mean())

    # record at this track
    track = ["driver", "circuit"]
    df["circuit_wins"] = past(track, "won", lambda s: s.expanding().sum())
    df["circuit_avg"] = past(track, "position", lambda s: s.expanding().mean())

    # new drivers and teams have no history, so use neutral values
    df = df.fillna({"driver_form": 10, "team_form": 10, "driver_wins": 0, "driver_points": 0,
                    "team_wins": 0, "dnf_rate": 0.1, "circuit_wins": 0})
    df["circuit_avg"] = df["circuit_avg"].fillna(df["driver_form"])
    return df.sort_values(["season", "round"]).reset_index(drop=True)


if __name__ == "__main__":
    features = build_features(pd.read_csv("data/races.csv"))
    features.to_csv("data/features_v2.csv", index=False)
    print("Saved data/features_v2.csv", features.shape)
