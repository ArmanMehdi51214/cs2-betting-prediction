from src.ingestion.api_client import PandaScoreAPIClient


def main() -> None:
    client = PandaScoreAPIClient()

    data = client.get("/csgo/matches", params={"page": 1, "per_page": 5})
    print(f"Returned records: {len(data)}")

    if data:
        print("First match keys:")
        print(list(data[0].keys()))


if __name__ == "__main__":
    main()