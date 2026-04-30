from src.ingestion.api_client import PandaScoreAPIClient


def main():
    client = PandaScoreAPIClient()

    game_id = 167900

    endpoints = [
        f"/csgo/games/{game_id}",
        f"/csgo/games/{game_id}/",
    ]

    for endpoint in endpoints:
        print(f"\nTesting {endpoint}")
        try:
            data = client.get(endpoint)
            print(data)
        except Exception as e:
            print("FAILED:", e)


if __name__ == "__main__":
    main()