function test_legacy_metrics()
%TEST_LEGACY_METRICS Toolbox-free checks of the task-cell evaluation API.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'eval'));

% A completely wrong classifier receives zero positive-class F1.
y = {[1;-1]};
wrong = {[-1,1]};
assert(evalMacroF1(wrong,y) == 0 && evalMicroF1(wrong,y) == 0);
assert(evalMacroF1({0},{0}) == 0 && evalMicroF1({-1},{-1}) == 0);

% Two tasks have 1 and 0 true positives, with denominators 2 and 4.
% Row cells, column cells and unequal task lengths must all work.
target = {[1,-1],[1;1;1;0]};
pred = {[1;0],[0,0,0,1]};
[res,names] = evaluation(pred,pred,target,3,true);
assert(strcmp(names,'Time AUC Accuracy MacroF1 MicroF1'));
checkClose(res,[3;1/2;1/2;1/2;1/3]);
checkClose(evalAccuracy(pred.',target),1/2);
checkClose(evalMacroF1(pred,target.'),1/2);
checkClose(evalMicroF1(pred.',target.'),1/3);

% Ties, single-class tasks, and agreement with the matrix API.
Y = [1,-1,-1;-1,1,-1;1,-1,-1;-1,1,-1];
S = [1,0,-1;1,0,-1;0.5,0,-1;0,0,-1];
P = 2*(S >= 0)-1;
[auc,accuracy,detail] = split_metrics(Y,S);
asCells = @(x) num2cell(x,1);
res = evaluation(asCells(P),asCells(S),asCells(Y),0,true);
checkClose(res,[0;auc;accuracy;detail.macroF1;detail.microF1]);
checkClose(auc,9/16);
checkClose(scoreAUC([1 0],sparse([0;0])),1/2);
assert(isnan(scoreAUC([1;1],[0;1])));
assert(isnan(evalAUC({1,[-1 0]},{1,[0 0]})));

% Regression metrics average task errors, preserving the original NMSE scale.
[res,names] = evaluation([],{1,uint8([1 2])},{1,uint8([4;6])},2,false);
assert(strcmp(names,'Time RMSE MAE'));
checkClose(res,[2;sqrt(25/2)/2;7/4]);
checkClose(evalNMSE({1,[1 2]},{1,[4;6]}),5/6);
assert(isnan(evalNMSE({0},{1})));

% Dense and sparse rankings use the same ordering for ties and zero scores.
scores = [0 0;0 1;-1 0];
labels = [1 -1;-1 1;1 -1];
expected = [1;1/2;1/2];
checkClose(precision_k(scores,labels,3),expected);
checkClose(precision_k(sparse(scores),sparse(labels > 0),3),expected);

% Shape mismatches must never truncate tasks or broadcast scalars.
expectError(@() evalAUC({1},{1,1}),'evaluation:Tasks');
expectError(@() evalMicroF1({1},{[1 -1]}),'evaluation:Samples');
expectError(@() evalMAE({NaN},{0}),'evaluation:Samples');
expectError(@() precision_k(scores,labels,4),'evaluation:Rank');
disp('Legacy evaluation tests passed.');
end

function checkClose(actual,expected)
assert(isequal(size(actual),size(expected)) && norm(actual-expected) < 1e-12);
end

function expectError(f,identifier)
try
    f();
catch err
    assert(strcmp(err.identifier,identifier));
    return
end
error('Expected error %s.',identifier);
end
