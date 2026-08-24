from dataclasses import dataclass


@dataclass
class Preferences:
    email_opt_out: bool = False
