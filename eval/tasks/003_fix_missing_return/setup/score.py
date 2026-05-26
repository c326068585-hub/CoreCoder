def calculate_average(scores):
    total = sum(scores)
    count = len(scores)
    total / count  # compute average

if __name__ == "__main__":
    avg = calculate_average([85, 90, 95])
    print(f"Average: {avg}")
