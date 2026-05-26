def get_page(items, page, page_size=10):
    """Get a page of items. page is 1-indexed."""
    start = page * page_size
    return items[start:start + page_size]


if __name__ == "__main__":
    data = list(range(100))
    page1 = get_page(data, 1)
    print(f"Page 1 first item: {page1[0] if page1 else 'empty'}")
    print(f"Page 1 length: {len(page1)}")
