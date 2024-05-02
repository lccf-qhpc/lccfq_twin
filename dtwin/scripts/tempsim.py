import time
import random
import numpy as np
import influxdb_client
from influxdb_client.client.write_api import SYNCHRONOUS

# Configure InfluxDB connection parameters
host = 'localhost'  # InfluxDB host
port = 8086  # InfluxDB port
bucket = "QDTwin"
org = "NCSA"
token = "aepo8ptvUCT3K_JOjW26fkQEYAsCTsjG5JfLRlvj_cOgTofVXsnaWOLiCJiT4aHzJylwSBR3Ve_2FQgBtYjIzw=="
url = "http://localhost:8086/"

client = influxdb_client.InfluxDBClient(
    url=url,
    token=token,
    org=org
)

write_api = client.write_api(write_options=SYNCHRONOUS)


# Function to generate random temperature data
def generate_temperature_data():
    base_temperatures = [300, 50, 4, 0.02]  # Base temperatures in Kelvin
    while True:
        current_time = int(time.time() * 1e3)  # Current time in milliseconds
        for base_temp in base_temperatures:
            temperature = base_temp + random.uniform(-0.05, 0.05)*np.sqrt(base_temp)  # Random variation
            p = influxdb_client.Point("temperature").tag("location", f"fridge{base_temp}").field('value', temperature)
            write_api.write(bucket=bucket, org=org, record=p)

        time.sleep(1)  # Adjust the sleep duration as needed


if __name__ == "__main__":
    generate_temperature_data()
