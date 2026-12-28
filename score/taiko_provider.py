import sqlite3

from data import repository
from data.model import NetworkConfig, Score, ScoreModelWeight
from score.std_provider import STDScoreDataProvider


class TaikoScoreDataProvider(STDScoreDataProvider):
    """
    Score data provider for osu!taiko.

    osu!taiko shares the HD/HR/DT bitmask, 1,000,000 score scale and PP
    normalization of osu!standard, so all ALS sampling logic is inherited.
    The only difference is that temporary indexed tables are restricted to
    taiko scores (and exclude Flashlight scores, matching the std provider).
    """

    def __init__(self, weights: ScoreModelWeight, config: NetworkConfig,
                 connection: sqlite3.Connection, online=False):
        super().__init__(weights, config, connection, online=online)
        if not online:
            with connection:
                mode_filter = f"WHERE {Score.GAME_MODE} == 'taiko' AND NOT {Score.IS_EZ} AND NOT {Score.IS_FL} AND NOT {Score.IS_HT} "
                for table_name, order_by in [("Score_b", f"({Score.BEATMAP_ID} / 1000)"),
                                             ("Score_u", f"({Score.USER_ID} / 1000)")]:
                    connection.execute(f"DROP TABLE IF EXISTS {table_name}")
                    connection.execute(f"CREATE TABLE {table_name} as "
                                       f"SELECT {Score.USER_ID}, {Score.BEATMAP_ID}, "
                                       f"{Score.PP}, {Score.IS_DT}, {Score.IS_HR}, {Score.IS_HD} "
                                       f"FROM {Score.TABLE_NAME} {mode_filter}"
                                       f"ORDER BY {order_by}")
                repository.create_index(connection, "score_b_beatmap", "Score_b", [Score.BEATMAP_ID])
                repository.create_index(connection, "score_u_user", "Score_u", [Score.USER_ID])
