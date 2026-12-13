"""The apps. Import order fixes the order families are listed in."""

from . import billing, bookings, inventory, leave, orders, support

APPS = [orders.app, bookings.app, support.app, billing.app, inventory.app, leave.app]
