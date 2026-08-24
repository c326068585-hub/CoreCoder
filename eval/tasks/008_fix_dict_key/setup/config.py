settings = {
    "host": "localhost",
    "port": 8080,
    "debug_mode": True,
}

if __name__ == "__main__":
    print(f"Server: {settings['host']}:{settings['port']}")
    if settings.get("debug"):
        print("Debug mode: ON")
    else:
        print("Debug mode: OFF")
