function [results,metricList] = evaluation(Ypre,Yout,Yte,time,flagRC)
%EVALUATION Summarize classification or regression for task cell vectors.
% Ypre holds labels, Yout scores, and Yte targets. Each task may have a
% different sample count. Cells and their contents may be rows or columns.
% Classification labels use 0/1 or -1/+1. AUC omits single-class tasks.
% Regression uses Yout and ignores Ypre. The first entry is always time.
time = double(time);
if flagRC
    [accuracy,macroF1,microF1] = classificationMetrics(Ypre,Yte);
    results = [time; evalAUC(Yout,Yte); accuracy; macroF1; microF1];
    metricList = 'Time AUC Accuracy MacroF1 MicroF1';
else
    results = [time; evalRMSE(Yout,Yte); evalMAE(Yout,Yte)];
    metricList = 'Time RMSE MAE';
end
end
