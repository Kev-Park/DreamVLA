"""Isolate placement/opening drive proposals without disturbing the held carry.

Use the worst SDK-contact finger chain's proximal/distal joints. Trial variants
start at, or 0.2 seconds before, the existing source-attributed opening; all
commands before that remain bitwise unchanged. No physical reference, body,
object, scene, policy action, reward or native limit is changed. This is only a
proposal bank: materialize a selected result and independently revalidate it.
"""
from .prepare_native_contact_command_bank import main

if __name__=='__main__':main(release_only=True)
