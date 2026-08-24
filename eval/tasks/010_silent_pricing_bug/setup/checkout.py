from pricing import final_total


def checkout(prices, membership=None):
    return final_total(prices, membership)


if __name__ == "__main__":
    print(f"Gold total: {checkout([120, 80], 'gold'):.2f}")
