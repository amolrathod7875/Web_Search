from ddgs import DDGS

query = input("Enter your query : ")

results = DDGS().text(query, max_results=5)

for result in results:
    print("Title :", result["title"])
    print("URL : ", result["href"])
    print("Description :", result["body"])
    print("-" * 60)