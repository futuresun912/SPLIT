function test_numeric_inputs()
%TEST_NUMERIC_INPUTS Mixed numeric types must preserve fractional columns.
x = {int8([1;2]),[.1;.3]};
z = {[1;2],[.1;.3]};
y = {int8([1;-1])};
d = {[1;-1]};
o = struct('lambda1',.01,'lambda2',.1,'eta',.03,'numK',1, ...
    'flagA',true,'flagB',true,'balance',true,'flagRho','line', ...
    'nIter',4,'absTol',0,'flagRC',false);
a = SPLIT_train(x,y,o);
b = SPLIT_train(z,d,o);
assert(norm(a-b)<1e-10);
[~,s] = SPLIT_test(x,[.333;.2],o);
assert(norm(s{1}-[.353;.726]/2)<1e-12);
try
    benchmark_prediction('object-test','');
    error('Official Test cannot be used for selection.');
catch err
    assert(strcmp(err.identifier,'SPLIT:Dataset'));
end
disp('SPLIT numeric input and test partition checks passed.');
end
