function test_SPLIT()
%TEST_SPLIT Run the numerical, demo preprocessing and evaluation checks.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'tests'),fullfile(root,'utils'));
test_split_solver;
test_warm_proxy;
test_split_warm;
test_split_tune;
test_split_balance;
test_numeric_inputs;
test_legacy_metrics;
end
