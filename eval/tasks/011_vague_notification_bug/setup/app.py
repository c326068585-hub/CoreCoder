from orders import ship_order
from preferences import Preferences


sent = []
ship_order("Ada", Preferences(email_opt_out=True), lambda *args: sent.append(args))
print(f"emails sent: {len(sent)}")
