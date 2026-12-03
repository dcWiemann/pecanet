from pecanet.run_simulation import configure_logging, run_simulation_from_file

if __name__ == "__main__":
    configure_logging()
    run_simulation_from_file('test_data/test_2v_series2.json')
