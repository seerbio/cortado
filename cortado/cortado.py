"""
This is the command line interface for cortado
"""
import os
import sys
import time
import logging
import click


@click.command()
@click.option(
    "-f",
    "--file_root",
    required=False,
    type=str,
    help="This string will be added as a prefix to all output file names.",
)
@click.option(
    "-o",
    "--output_dir",
    required=False,
    type=str,
    help=(
        "The directory where output files will be created. Defaults to "
        "the current working directory."
    ),
)
def main(file_root: str, output_dir: str):
    """The CLI entry point"""
    start_time = time.time()

    # Set up logging files
    log_file = "cortado.log.txt"
    if file_root is not None:
        log_file = file_root + "." + log_file
    if output_dir is None:
        output_dir = os.getcwd()

    # Configure logging
    logging.basicConfig(
        filename=os.path.join(output_dir, log_file),
        filemode="w+",
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )

    # Write logs to stderr as well
    logging.getLogger().addHandler(logging.StreamHandler())

    logging.info("cortado")
    logging.info("Written by Seth Just for ")
    logging.info(
        "Seer, Inc. (https://seer.bio/)"
    )
    logging.info("Command issued:")
    logging.info("%s", " ".join(sys.argv))
    logging.info("")
    logging.info("Starting Analysis")
    logging.info("=================")

    # Create dataset object
    #TODO

    # Assign confidence
    #TODO

    # Write result to file
    # logging.info("Writing results...")
    #TODO

    # Calculate how long the confidence estimation took
    end_time = time.time()
    total_time = end_time - start_time
    logging.info("==== DONE! =====")
    logging.info("Wall Time: %.2fs", total_time)


if __name__ == "__main__":
    main()
