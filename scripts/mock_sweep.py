"""
To make sure this works, you need to run the module, dtwin.services.communication.py as a script to start the server.
"""

import labcore.measurement as lm

from dtwin.services.sweep import RecordDtwinData

@RecordDtwinData(lm.indep("x"), lm.dep("y", depends_on=["x"]))
def foo(*args, **kwargs):
    """
    This function needs to create whatever will tell the server to do.
    """
    return {"x": 5, "y":5}


if __name__ == "__main__":
    sweep = foo()
    print(f'got the sweep({sweep})')
    # run the sweep
    for data in sweep:
        print(data)
