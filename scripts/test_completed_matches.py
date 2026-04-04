from src.ingestion.api_client import PandaScoreAPIClient


def main() -> None:
    client = PandaScoreAPIClient()

    data = client.get(
        "/csgo/matches",
        params={
            "page": 1,
            "per_page": 5,
            "filter[status]": "finished",
        },
    )

    print(f"Returned records: {len(data)}")

    if data:
        first = data[0]
        print("Keys:", list(first.keys()))
        print("status:", first.get("status"))
        print("winner:", first.get("winner"))
        print("results:", first.get("results"))
        print("games:", first.get("games"))
        print("opponents:", first.get("opponents"))


if __name__ == "__main__":
    main()