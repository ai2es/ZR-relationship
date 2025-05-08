import nexradaws
import six
from parser import create_parser
import os

def download_files_aws(args):
    
    if args is None:
        # parse the command line arguments
        args = create_parser().parse_args()
    # Print the arguments
    print(args)
    
    baselocation = args.storePath
    templocation = baselocation + '/' + str(args.year) + '/' + str(args.month) + '/' + str(args.day) + '/' + args.location
    
    # Check if the path exists, if not create it
    if not os.path.exists(templocation):
        os.makedirs(templocation)
    
    conn = nexradaws.NexradAwsInterface()
    scans = conn.get_avail_scans(args.year, args.month, args.day, args.location)

    localfiles = conn.download(scans,templocation)
    six.print_(localfiles.success)
    six.print_(localfiles.success[0].filepath)

    return None

if __name__ == "__main__":
    
    args = create_parser().parse_args()
    
    download_files_aws(args)